using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text;

namespace TokenSortMatch;

/// <summary>
/// Exact Levenshtein distance on bytes. Each insertion, deletion or substitution costs
/// one. No normalization or token sorting is applied. Zero bytes are ordinary data.
/// </summary>
public sealed class ByteLevenshtein
{
	readonly TokenSortIndex _index;

	/// <summary>Returns the minimum number of byte edits from <paramref name="a"/> to <paramref name="b"/>.</summary>
	public static int Distance(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
	{
		var prefix = a.CommonPrefixLength(b);
		a = a[prefix..];
		b = b[prefix..];
		while (!a.IsEmpty && !b.IsEmpty && a[^1] == b[^1])
		{
			a = a[..^1];
			b = b[..^1];
		}
		if (a.IsEmpty || b.IsEmpty) return a.Length + b.Length;
		return a.Length <= b.Length ? TokenSortIndex.ByteDistance(a, b) : TokenSortIndex.ByteDistance(b, a);
	}

	/// <summary>Indexes a snapshot of the items for repeated queries. Safe for concurrent reads.</summary>
	public ByteLevenshtein(IReadOnlyList<byte[]> items)
	{
		ArgumentNullException.ThrowIfNull(items);
		var patterns = new string[items.Count];
		var longest = 0;
		for (var i = 0; i < patterns.Length; i++)
		{
			var bytes = items[i] ?? throw new ArgumentException($"items[{i}] is null.", nameof(items));
			// A one-to-one byte -> char mapping lets the existing mask builder consume all 256 values.
			patterns[i] = Encoding.Latin1.GetString(bytes);
			longest = Math.Max(longest, bytes.Length);
		}
		_index = new TokenSortIndex(patterns, longest, 256);
	}

	/// <summary>Number of indexed items.</summary>
	public int Count => _index.Count;

	/// <summary>Returns distances to all indexed items in input order.</summary>
	public int[] DistanceAll(ReadOnlySpan<byte> query)
	{
		var distances = new int[Count];
		DistanceAll(query, distances);
		return distances;
	}

	/// <summary>Writes the first <see cref="Count"/> distances in input order and leaves any tail untouched.</summary>
	/// <exception cref="ArgumentException">The destination has fewer than <see cref="Count"/> entries.</exception>
	public void DistanceAll(ReadOnlySpan<byte> query, Span<int> distances)
	{
		if (distances.Length < Count) throw new ArgumentException("Destination is too short.", nameof(distances));
		_index.ByteDistances(query, distances, Count);
	}

	/// <summary>Returns distances for every pair i &lt; j in row order: (0,1), (0,2), …, (1,2), ….</summary>
	public static int[] AllPairs(IReadOnlyList<byte[]> items)
	{
		ArgumentNullException.ThrowIfNull(items);
		var size = (long)items.Count * (items.Count - 1) / 2;
		if (size > Array.MaxLength) throw new ArgumentOutOfRangeException(nameof(items), "Too many pairs for an array.");
		var distances = GC.AllocateUninitializedArray<int>((int)size);
		new ByteLevenshtein(items)._index.BytePairs(items, distances);
		return distances;
	}
}

public sealed partial class TokenSortIndex
{
	// In sorted order every query takes only the preceding patterns. This keeps the shorter
	// operand in the bit masks. Scatter back to the caller's original i < j triangle.
	internal void BytePairs(IReadOnlyList<byte[]> items, Span<int> distances)
	{
		for (var i = 1; i < Count; i++)
			ByteDistances(items[_sortedToOriginal[i]], distances, i);
	}

	readonly ref struct DistanceWriter(Span<int> distances, int count, int query)
	{
		readonly Span<int> _distances = distances;

		public void Write(int item, int distance)
		{
			if (query >= 0)
			{
				var j = query;
				if (item > j) (item, j) = (j, item);
				item = (int)(((long)item * (2 * count - item - 1)) >> 1) + (j - item - 1);
			}
			_distances[item] = distance;
		}
	}

	static Span<int> ByteOffsets(int length)
	{
		var worker = GetWorker();
		if (worker.Codes.Length < length) worker.Codes = new int[length];
		return worker.Codes.AsSpan(0, length);
	}

	internal void ByteDistances(ReadOnlySpan<byte> query, Span<int> distances, int take)
	{
		var output = new DistanceWriter(distances, Count, take == Count ? -1 : _sortedToOriginal[take]);
		for (var i = 0; i < Math.Min(take, _b8.SortedBase); i++)
			output.Write(_sortedToOriginal[i], query.Length);
		var offsets = ByteOffsets(query.Length);
		ByteBucket(_b8, query, offsets, take, output);
		ByteBucket(_b16, query, offsets, take, output);
		ByteBucket(_b32, query, offsets, take, output);
		ByteBucket(_b64, query, offsets, take, output);

		var left = take - _longStart;
		if (left <= 0) return;
		var lanes = _longLanes;
		var state = GetWorker().Blocks(2 * _maxBlocks * lanes);
		foreach (var group in _longGroups)
		{
			for (var j = 0; j < query.Length; j++) offsets[j] = group.LocalOffset[_charIdx[query[j]]];
			var size = group.Blocks * lanes;
			var p = state.AsSpan(0, size);
			var m = state.AsSpan(size, size);
			MyersBlocks(offsets, group.PeqT, p, m, lanes);
			for (var lane = 0; lane < Math.Min(lanes, left); lane++)
				output.Write(group.OriginalIndex[lane], Finish(p, m, lane, lanes, group.Lengths[lane], query.Length));
			if ((left -= lanes) <= 0) return;
		}
		for (var i = 0; i < left; i++)
		{
			var item = _longItems[i];
			for (var j = 0; j < query.Length; j++) offsets[j] = item.LocalOffset[_charIdx[query[j]]];
			var p = state.AsSpan(0, item.Blocks);
			var m = state.AsSpan(item.Blocks, item.Blocks);
			MyersBlocks(offsets, item.Peq, p, m, 1);
			output.Write(item.OriginalIndex, Finish(p, m, 0, 1, item.Length, query.Length));
		}
	}

	void ByteBucket<T>(Bucket<T> bucket, ReadOnlySpan<byte> query, Span<int> offsets, int take, DistanceWriter output)
		where T : unmanaged, IBinaryInteger<T>
	{
		var end = take - bucket.SortedBase;
		if (end <= 0 || bucket.Segments.Length == 0) return;
		var lanes = UseVector512 ? Vector512<T>.Count : Vector256.IsHardwareAccelerated ? Vector256<T>.Count : 1;
		Span<T> p = stackalloc T[lanes];
		Span<T> m = stackalloc T[lanes];
		foreach (var seg in bucket.Segments)
		{
			if (seg.Col0 >= end) break;
			// Unlike LCS, even a byte absent from this segment advances the edit matrix.
			for (var j = 0; j < query.Length; j++) offsets[j] = seg.LocalOffset[_charIdx[query[j]]];
			var stop = Math.Min(end, seg.Col0 + seg.Width);
			for (var col = seg.Col0; col < stop; col += lanes)
			{
				ref var masks = ref seg.PeqT[col - seg.Col0];
				if (UseVector512)
				{
					var plus = Vector512<T>.AllBitsSet;
					var minus = Vector512<T>.Zero;
					foreach (var off in offsets)
					{
						var hp = Vector512<T>.Zero;
						var hm = Vector512<T>.Zero;
						Step(ref plus, ref minus, Vector512.LoadUnsafe(ref Unsafe.Add(ref masks, off)), ref hp, ref hm);
					}
					plus.CopyTo(p);
					minus.CopyTo(m);
				}
				else if (Vector256.IsHardwareAccelerated)
				{
					var plus = Vector256<T>.AllBitsSet;
					var minus = Vector256<T>.Zero;
					foreach (var off in offsets)
					{
						var hp = Vector256<T>.Zero;
						var hm = Vector256<T>.Zero;
						Step(ref plus, ref minus, Vector256.LoadUnsafe(ref Unsafe.Add(ref masks, off)), ref hp, ref hm);
					}
					plus.CopyTo(p);
					minus.CopyTo(m);
				}
				else
				{
					// Without SIMD all short items use the ulong bucket.
					MyersBlocks(offsets, MemoryMarshal.Cast<T, ulong>(seg.PeqT.AsSpan(col - seg.Col0)),
						MemoryMarshal.Cast<T, ulong>(p), MemoryMarshal.Cast<T, ulong>(m), 1);
				}
				for (var lane = 0; lane < Math.Min(lanes, stop - col); lane++)
				{
					var live = bucket.LenMaskCol[col + lane];
					if (live == T.Zero) break;
					var delta = int.CreateTruncating(T.PopCount(p[lane] & live)) - int.CreateTruncating(T.PopCount(m[lane] & live));
					output.Write(_sortedToOriginal[bucket.SortedBase + col + lane], query.Length + delta);
				}
			}
		}
	}

	internal static int ByteDistance(ReadOnlySpan<byte> pattern, ReadOnlySpan<byte> text)
	{
		var blocks = 1 + ((pattern.Length - 1) >> 6);
		Span<int> rows = stackalloc int[256];
		rows.Clear();
		var size = blocks; // absent bytes use the all-zero first row
		foreach (var b in pattern)
			if (rows[b] == 0)
			{
				rows[b] = size;
				size = checked(size + blocks);
			}
		var scratch = GetWorker().Blocks(checked(size + 2 * blocks));
		var masks = scratch.AsSpan(0, size);
		masks.Clear();
		for (var i = 0; i < pattern.Length; i++) masks[rows[pattern[i]] + (i >> 6)] |= 1UL << (i & 63);
		var offsets = ByteOffsets(text.Length);
		for (var i = 0; i < text.Length; i++) offsets[i] = rows[text[i]];
		var p = scratch.AsSpan(size, blocks);
		var m = scratch.AsSpan(size + blocks, blocks);
		MyersBlocks(offsets, masks, p, m, 1);
		return Finish(p, m, 0, 1, pattern.Length, text.Length);
	}

	// Myers (1999): p and m mark +1 and -1 vertical differences in the current column.
	// Each column starts at the text length so far. Only real pattern bits contribute.
	static int Finish(ReadOnlySpan<ulong> p, ReadOnlySpan<ulong> m, int lane, int lanes, int length, int distance)
	{
		var last = lane + ((length - 1) >> 6) * lanes;
		for (var i = lane; i < last; i += lanes)
			distance += BitOperations.PopCount(p[i]) - BitOperations.PopCount(m[i]);
		var mask = TokenSort.LastBlockMask(length);
		return distance + BitOperations.PopCount(p[last] & mask) - BitOperations.PopCount(m[last] & mask);
	}

	static void MyersBlocks(ReadOnlySpan<int> offsets, ReadOnlySpan<ulong> masks, Span<ulong> p, Span<ulong> m, int lanes)
	{
		p.Fill(ulong.MaxValue);
		m.Clear();
		if (lanes == 1)
		{
			foreach (var off in offsets)
			{
				ulong hp = 1, hm = 0;
				for (var i = 0; i < p.Length; i++)
				{
					var eq = masks[off + i];
					var x = eq | m[i];
					eq |= hm;
					var d = (unchecked((eq & p[i]) + p[i]) ^ p[i]) | eq;
					var plus = m[i] | ~(d | p[i]);
					var minus = p[i] & d;
					var shifted = (plus << 1) | hp;
					p[i] = (minus << 1) | hm | ~(shifted | x);
					m[i] = shifted & x;
					hp = plus >> 63;
					hm = minus >> 63;
				}
			}
		}
		else if (UseVector512)
		{
			var pv = MemoryMarshal.Cast<ulong, Vector512<ulong>>(p);
			var mv = MemoryMarshal.Cast<ulong, Vector512<ulong>>(m);
			foreach (var off in offsets)
			{
				var hp = Vector512<ulong>.Zero;
				var hm = Vector512<ulong>.Zero;
				for (var i = 0; i < pv.Length; i++)
					Step(ref pv[i], ref mv[i], Vector512.LoadUnsafe(in masks[off + i * lanes]), ref hp, ref hm);
			}
		}
		else
		{
			var pv = MemoryMarshal.Cast<ulong, Vector256<ulong>>(p);
			var mv = MemoryMarshal.Cast<ulong, Vector256<ulong>>(m);
			foreach (var off in offsets)
			{
				var hp = Vector256<ulong>.Zero;
				var hm = Vector256<ulong>.Zero;
				for (var i = 0; i < pv.Length; i++)
					Step(ref pv[i], ref mv[i], Vector256.LoadUnsafe(in masks[off + i * lanes]), ref hp, ref hm);
			}
		}
	}

	// The vector versions store the complement of the positive horizontal difference:
	// shifting in a zero supplies the first row's +1 without a separate OR in every lane.
	// The negative carry also seeds the addition, but isn't a match in x. Doubling shifts
	// within a lane even for bytes, which have no packed shift instruction.
	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void Step<T>(ref Vector512<T> p, ref Vector512<T> m, Vector512<T> eq, ref Vector512<T> hp, ref Vector512<T> hm)
		where T : unmanaged
	{
		var x = eq | m;
		eq |= hm;
		var d = (((eq & p) + p) ^ p) | eq;
		var notPlus = (d | p) & ~m;
		var minus = p & d;
		var shifted = (notPlus + notPlus) | hp;
		p = (minus + minus) | hm | (shifted & ~x);
		m = x & ~shifted;
		hp = notPlus >>> (Unsafe.SizeOf<T>() * 8 - 1);
		hm = minus >>> (Unsafe.SizeOf<T>() * 8 - 1);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void Step<T>(ref Vector256<T> p, ref Vector256<T> m, Vector256<T> eq, ref Vector256<T> hp, ref Vector256<T> hm)
		where T : unmanaged
	{
		var x = eq | m;
		eq |= hm;
		var d = (((eq & p) + p) ^ p) | eq;
		var notPlus = (d | p) & ~m;
		var minus = p & d;
		var shifted = (notPlus + notPlus) | hp;
		p = (minus + minus) | hm | (shifted & ~x);
		m = x & ~shifted;
		hp = notPlus >>> (Unsafe.SizeOf<T>() * 8 - 1);
		hm = minus >>> (Unsafe.SizeOf<T>() * 8 - 1);
	}
}
