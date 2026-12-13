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
	// Earlier buckets supply the patterns. Inside a single-word bucket the lane width
	// is fixed, so use the shorter item as the query and scan the suffix instead.
	// Long groups still take a prefix to keep the number of blocks small.
	internal void BytePairs(IReadOnlyList<byte[]> items, Span<int> distances)
	{
		if (Count < 2) return;
		for (var i = 0; i < Count; i++)
			ByteDistances(items[_sortedToOriginal[i]], distances, i);
	}

	readonly ref struct DistanceWriter(Span<int> distances, int count, int query)
	{
		readonly Span<int> _distances = distances;
		readonly int _rowOffset = query < 0 ? 0 : RowOffset(query, count);

		// Add the larger original index to get the position in the i < j triangle.
		static int RowOffset(int i, int n) => (int)(((long)i * (2 * n - i - 1)) >> 1) - i - 1;

		public void Write(int item, int distance)
		{
			if (query >= 0)
				item = item > query ? _rowOffset + item : RowOffset(item, count) + query;
			_distances[item] = distance;
		}
	}

	static Span<int> ByteOffsets(int length)
	{
		var worker = GetWorker();
		if (worker.Codes.Length < length) worker.Codes = new int[length];
		return worker.Codes.AsSpan(0, length);
	}

	// Count denotes an independent query against the entire index.
	internal void ByteDistances(ReadOnlySpan<byte> query, Span<int> distances, int sortedQuery)
	{
		var output = new DistanceWriter(distances, Count, sortedQuery == Count ? -1 : _sortedToOriginal[sortedQuery]);
		for (var i = 0; i < Math.Min(sortedQuery, _b8.SortedBase); i++)
			output.Write(_sortedToOriginal[i], query.Length);
		// Clip each bucket at its real end so the result loop never sees pad lanes.
		if (_b8.SortedBase <= sortedQuery && _b8.SortedBase < _longStart)
		{
			var offsets = ByteOffsets(query.Length);
			if (_b8.SortedBase < _b16.SortedBase) ByteBucket(_b8, query, offsets, sortedQuery, _b16.SortedBase, output);
			if (_b16.SortedBase < _b32.SortedBase) ByteBucket(_b16, query, offsets, sortedQuery, _b32.SortedBase, output);
			if (_b32.SortedBase < _b64.SortedBase) ByteBucket(_b32, query, offsets, sortedQuery, _b64.SortedBase, output);
			if (_b64.SortedBase < _longStart) ByteBucket(_b64, query, offsets, sortedQuery, _longStart, output);
		}

		var left = sortedQuery - _longStart;
		if (left <= 0) return;
		var lanes = _longLanes;
		// All two-block groups come first. Only the last group of a batch can be partial.
		var batch = TwoBlockBatchSize;
		var first = 0;
		while (Vector256.IsHardwareAccelerated && left > (batch - 1) * lanes && _longGroups[first + batch - 1].Blocks == 2)
		{
			if (UseVector512) MyersTwoBlocks<Vector512<ulong>, Myers512<ulong>>(query, first, left, output);
			else MyersTwoBlocks<Vector256<ulong>, Myers256<ulong>>(query, first, left, output);
			first += batch;
			if ((left -= batch * lanes) <= 0) return;
		}
		var state = GetWorker().Blocks(2 * _maxBlocks * lanes);
		foreach (var group in _longGroups.AsSpan(first))
		{
			// A partial prefix can stop before the longest lane in this group.
			var blocks = left < lanes ? (group.Lengths[left - 1] + 63) >> 6 : group.Blocks;
			var size = blocks * lanes;
			var p = state.AsSpan(0, size);
			var m = state.AsSpan(size, size);
			if (UseVector512) MyersBlocks<Vector512<ulong>, Myers512<ulong>>(query, group, p, m);
			else MyersBlocks<Vector256<ulong>, Myers256<ulong>>(query, group, p, m);
			for (var lane = 0; lane < Math.Min(lanes, left); lane++)
				output.Write(group.OriginalIndex[lane], Finish(p, m, lane, lanes, group.Lengths[lane], query.Length));
			if ((left -= lanes) <= 0) return;
		}
		var scalarOffsets = ByteOffsets(query.Length);
		for (var i = 0; i < left; i++)
		{
			var item = _longItems[i];
			for (var j = 0; j < query.Length; j++) scalarOffsets[j] = item.LocalOffset[_charIdx[query[j]]];
			var p = state.AsSpan(0, item.Blocks);
			var m = state.AsSpan(item.Blocks, item.Blocks);
			MyersScalar(scalarOffsets, item.Peq, p, m);
			output.Write(item.OriginalIndex, Finish(p, m, 0, 1, item.Length, query.Length));
		}
	}

	void ByteBucket<T>(Bucket<T> bucket, ReadOnlySpan<byte> query, Span<int> offsets, int sortedQuery, int bucketEnd, DistanceWriter output)
		where T : unmanaged, IBinaryInteger<T>
	{
		var end = bucketEnd - bucket.SortedBase;
		var skip = sortedQuery < bucketEnd ? sortedQuery - bucket.SortedBase + 1 : 0;
		if (sortedQuery < bucket.SortedBase || skip >= end) return;
		var lanes = UseVector512 ? Vector512<T>.Count : Vector256.IsHardwareAccelerated ? Vector256<T>.Count : 1;
		var width = Vector256.IsHardwareAccelerated ? 4 * lanes : 1;
		Span<T> p = stackalloc T[width];
		Span<T> m = stackalloc T[width];
		foreach (var seg in bucket.Segments)
		{
			if (seg.Col0 + seg.Width <= skip) continue;
			// Unlike LCS, even a byte absent from this segment advances the edit matrix.
			for (var j = 0; j < query.Length; j++) offsets[j] = seg.LocalOffset[_charIdx[query[j]]];
			var stop = Math.Min(end, seg.Col0 + seg.Width);
			// Round the suffix out to full vectors without reading past the row.
			// Prefer skipped columns on the left over an extra group at the right.
			var begin = Math.Max(skip, seg.Col0);
			var pad = Math.Min(begin - seg.Col0, (begin - stop) & (lanes - 1));
			for (var col = begin; col < stop;)
			{
				ref var masks = ref seg.PeqT[col - seg.Col0 - pad];
				var count = Math.Min(width - pad, stop - col);
				var groups = (count + pad + lanes - 1) / lanes;
				if (UseVector512)
					FlatBatch<T, Vector512<T>, Myers512<T>>(offsets, ref masks, p, m, groups);
				else if (Vector256.IsHardwareAccelerated)
					FlatBatch<T, Vector256<T>, Myers256<T>>(offsets, ref masks, p, m, groups);
				else
				{
					// Without SIMD all short items use the ulong bucket.
					MyersScalar(offsets, MemoryMarshal.Cast<T, ulong>(seg.PeqT.AsSpan(col - seg.Col0)),
						MemoryMarshal.Cast<T, ulong>(p), MemoryMarshal.Cast<T, ulong>(m));
				}

				var liveMasks = bucket.LenMaskCol.AsSpan(col, count);
				var order = _sortedToOriginal.AsSpan(bucket.SortedBase + col, count);
				var plusBits = p.Slice(pad, count);
				var minusBits = m.Slice(pad, count);
				for (var lane = 0; lane < count; lane++)
				{
					// m starts at zero and can only gain bits from eq, so it has no pad bits.
					var live = liveMasks[lane];
					var delta = int.CreateTruncating(T.PopCount(plusBits[lane] & live))
						- int.CreateTruncating(T.PopCount(minusBits[lane]));
					output.Write(order[lane], query.Length + delta);
				}
				col += count;
				pad = 0;
			}
		}
	}

	// Advance up to four independent vectors per byte. Each segment row is padded to
	// full vectors, but a partial batch must only load groups present in that row.
	static void FlatBatch<T, TVector, TKernel>(ReadOnlySpan<int> offsets, ref T masks, Span<T> p, Span<T> m, int groups)
		where T : unmanaged where TVector : unmanaged where TKernel : struct, IMyers<T, TVector>
	{
		[MethodImpl(MethodImplOptions.AggressiveInlining)]
		static void Step(ref TVector plus, ref TVector minus, ref T row, int group)
		{
			TVector hp = default, hm = default;
			TKernel.Step(ref plus, ref minus, ref row, group, ref hp, ref hm);
		}

		var pv = MemoryMarshal.Cast<T, TVector>(p);
		var mv = MemoryMarshal.Cast<T, TVector>(m);
		TVector p0 = TKernel.Ones, p1 = TKernel.Ones, p2 = TKernel.Ones, p3 = TKernel.Ones;
		TVector m0 = default, m1 = default, m2 = default, m3 = default;
		foreach (var off in offsets)
		{
			ref var row = ref Unsafe.Add(ref masks, off);
			Step(ref p0, ref m0, ref row, 0);
			if (groups > 1) Step(ref p1, ref m1, ref row, 1);
			if (groups > 2) Step(ref p2, ref m2, ref row, 2);
			if (groups > 3) Step(ref p3, ref m3, ref row, 3);
		}
		pv[0] = p0; mv[0] = m0;
		if (groups > 1) { pv[1] = p1; mv[1] = m1; }
		if (groups > 2) { pv[2] = p2; mv[2] = m2; }
		if (groups > 3) { pv[3] = p3; mv[3] = m3; }
	}

	internal static int ByteDistance(ReadOnlySpan<byte> pattern, ReadOnlySpan<byte> text)
	{
		if (pattern.Length > 64) return ByteDistanceBlocks(pattern, text);

		// With one word per byte we can index directly and skip both offset tables.
		var masks = GetWorker().Blocks(256).AsSpan(0, 256);
		masks.Clear();
		for (var i = 0; i < pattern.Length; i++) masks[pattern[i]] |= 1UL << i;
		var p = ulong.MaxValue;
		ulong m = 0;
		foreach (var b in text)
		{
			ulong hp = 0, hm = 0;
			ScalarStep(ref p, ref m, masks[b], ref hp, ref hm);
		}
		var live = TokenSort.LastBlockMask(pattern.Length);
		return text.Length + BitOperations.PopCount(p & live) - BitOperations.PopCount(m);
	}

	static int ByteDistanceBlocks(ReadOnlySpan<byte> pattern, ReadOnlySpan<byte> text)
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
		MyersScalar(offsets, masks, p, m);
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
		return distance + BitOperations.PopCount(p[last] & mask) - BitOperations.PopCount(m[last]);
	}

	static void MyersScalar(ReadOnlySpan<int> offsets, ReadOnlySpan<ulong> masks, Span<ulong> p, Span<ulong> m)
	{
		var p0 = ulong.MaxValue;
		ulong m0 = 0;
		if (p.Length == 1)
		{
			foreach (var off in offsets)
			{
				ulong hp = 0, hm = 0;
				ScalarStep(ref p0, ref m0, masks[off], ref hp, ref hm);
			}
		}
		else
		{
			var last = p.Length - 1;
			var pLast = ulong.MaxValue;
			ulong mLast = 0;
			p[1..last].Fill(ulong.MaxValue);
			m[1..last].Clear();
			foreach (var off in offsets)
			{
				ulong hp = 0, hm = 0;
				ScalarStep(ref p0, ref m0, masks[off], ref hp, ref hm);
				for (var i = 1; i < last; i++)
					ScalarStep(ref p[i], ref m[i], masks[off + i], ref hp, ref hm);
				ScalarStep(ref pLast, ref mLast, masks[off + last], ref hp, ref hm);
			}
			p[last] = pLast;
			m[last] = mLast;
		}
		p[0] = p0;
		m[0] = m0;
	}

	// In all three steps, match is a subset of p. In p + match + hm, each sum bit
	// XOR the two input bits gives the carry into that bit: Myers' negative horizontal
	// difference already shifted by one. A bit carries out when match is set, or when
	// p is set and the sum bit is clear. Only the top carry goes to the next block.
	// Storing the complement of the positive difference makes its initial carry zero.
	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void ScalarStep(ref ulong p, ref ulong m, ulong eq, ref ulong hp, ref ulong hm)
	{
		var match = eq & p;
		var sum = unchecked(match + p + hm);
		var shiftedMinus = sum ^ p ^ match;
		var notPlus = (sum | p | eq) & ~m;
		var x = eq | m;
		var shifted = (notPlus << 1) | hp;
		hp = notPlus >> 63;
		hm = (match | (p & ~sum)) >> 63;
		p = shiftedMinus | (shifted & ~x);
		m = x & ~shifted;
	}

	// Interleave independent two-word carry chains. A third group spills on AVX2.
	static int TwoBlockBatchSize => UseVector512 ? 3 : 2;

	void MyersTwoBlocks<TVector, TKernel>(ReadOnlySpan<byte> query, int first, int left, DistanceWriter output)
		where TVector : unmanaged where TKernel : struct, IMyers<ulong, TVector>
	{
		[MethodImpl(MethodImplOptions.AggressiveInlining)]
		static void Step(LongGroup group, int code, ref TVector p, ref TVector m, ref TVector pHi, ref TVector mHi)
		{
			ref var row = ref group.PeqT[group.LocalOffset[code]];
			TVector hp = default, hm = default;
			TKernel.Step(ref p, ref m, ref row, 0, ref hp, ref hm);
			TKernel.Step(ref pHi, ref mHi, ref row, 1, ref hp, ref hm);
		}

		var batch = TwoBlockBatchSize;
		var a = _longGroups[first];
		var b = _longGroups[first + 1];
		var c = UseVector512 ? _longGroups[first + 2] : null;
		TVector p0 = TKernel.Ones, p1 = TKernel.Ones, p2 = TKernel.Ones;
		TVector p3 = TKernel.Ones, p4 = TKernel.Ones, p5 = TKernel.Ones;
		TVector m0 = default, m1 = default, m2 = default, m3 = default, m4 = default, m5 = default;
		foreach (var ch in query)
		{
			var code = _charIdx[ch];
			Step(a, code, ref p0, ref m0, ref p1, ref m1);
			Step(b, code, ref p2, ref m2, ref p3, ref m3);
			if (UseVector512) Step(c!, code, ref p4, ref m4, ref p5, ref m5);
		}
		Span<TVector> ps = stackalloc TVector[batch * 2];
		Span<TVector> ms = stackalloc TVector[batch * 2];
		ps[0] = p0; ps[1] = p1; ps[2] = p2; ps[3] = p3;
		ms[0] = m0; ms[1] = m1; ms[2] = m2; ms[3] = m3;
		if (UseVector512) { ps[4] = p4; ps[5] = p5; ms[4] = m4; ms[5] = m5; }
		var plus = MemoryMarshal.Cast<TVector, ulong>(ps);
		var minus = MemoryMarshal.Cast<TVector, ulong>(ms);
		var lanes = _longLanes;
		for (var j = 0; j < batch; j++, left -= lanes)
		{
			var group = _longGroups[first + j];
			for (var lane = 0; lane < Math.Min(lanes, left); lane++)
				output.Write(group.OriginalIndex[lane],
					Finish(plus, minus, j * 2 * lanes + lane, lanes, group.Lengths[lane], query.Length));
		}
	}

	void MyersBlocks<TVector, TKernel>(ReadOnlySpan<byte> query, LongGroup group, Span<ulong> p, Span<ulong> m)
		where TVector : unmanaged where TKernel : struct, IMyers<ulong, TVector>
	{
		var pv = MemoryMarshal.Cast<ulong, TVector>(p);
		var mv = MemoryMarshal.Cast<ulong, TVector>(m);
		var blocks = pv.Length;
		// Long groups always have at least two blocks. Keep the first and last in
		// registers so their unused input and output carries disappear. AVX2 has
		// room for four block states before spilling, AVX-512 for at least eight.
		var middleStart = UseVector512 ? 7 : 3;
		if (blocks > middleStart + 1)
		{
			pv[middleStart..^1].Fill(TKernel.Ones);
			mv[middleStart..^1].Clear();
		}
		TVector p0 = TKernel.Ones, p1 = TKernel.Ones, p2 = TKernel.Ones, pLast = TKernel.Ones;
		TVector p3 = TKernel.Ones, p4 = TKernel.Ones, p5 = TKernel.Ones, p6 = TKernel.Ones;
		TVector m0 = default, m1 = default, m2 = default, mLast = default;
		TVector m3 = default, m4 = default, m5 = default, m6 = default;
		foreach (var code in query)
		{
			ref var row = ref group.PeqT[group.LocalOffset[_charIdx[code]]];
			TVector hp = default, hm = default;
			TKernel.Step(ref p0, ref m0, ref row, 0, ref hp, ref hm);
			if (blocks > 2) TKernel.Step(ref p1, ref m1, ref row, 1, ref hp, ref hm);
			if (blocks > 3) TKernel.Step(ref p2, ref m2, ref row, 2, ref hp, ref hm);
			if (UseVector512)
			{
				if (blocks > 4) TKernel.Step(ref p3, ref m3, ref row, 3, ref hp, ref hm);
				if (blocks > 5) TKernel.Step(ref p4, ref m4, ref row, 4, ref hp, ref hm);
				if (blocks > 6) TKernel.Step(ref p5, ref m5, ref row, 5, ref hp, ref hm);
				if (blocks > 7) TKernel.Step(ref p6, ref m6, ref row, 6, ref hp, ref hm);
			}
			for (var i = middleStart; i < blocks - 1; i++)
				TKernel.Step(ref pv[i], ref mv[i], ref row, i, ref hp, ref hm);
			TKernel.Step(ref pLast, ref mLast, ref row, blocks - 1, ref hp, ref hm);
		}
		pv[0] = p0; mv[0] = m0;
		if (blocks > 2) { pv[1] = p1; mv[1] = m1; }
		if (blocks > 3) { pv[2] = p2; mv[2] = m2; }
		if (UseVector512)
		{
			if (blocks > 4) { pv[3] = p3; mv[3] = m3; }
			if (blocks > 5) { pv[4] = p4; mv[4] = m4; }
			if (blocks > 6) { pv[5] = p5; mv[5] = m5; }
			if (blocks > 7) { pv[6] = p6; mv[6] = m6; }
		}
		pv[^1] = pLast; mv[^1] = mLast;
	}

	// Specialize the batch loops for each vector width. Doubling shifts within a lane
	// even for bytes, which have no packed left shift instruction.
	interface IMyers<T, TVector> where T : unmanaged where TVector : unmanaged
	{
		static abstract TVector Ones { get; }
		static abstract void Step(ref TVector p, ref TVector m, ref T row, int block, ref TVector hp, ref TVector hm);
	}

	readonly struct Myers512<T> : IMyers<T, Vector512<T>> where T : unmanaged
	{
		public static Vector512<T> Ones => Vector512<T>.AllBitsSet;

		[MethodImpl(MethodImplOptions.AggressiveInlining)]
		public static void Step(ref Vector512<T> p, ref Vector512<T> m, ref T row, int block,
			ref Vector512<T> hp, ref Vector512<T> hm)
		{
			var eq = Vector512.LoadUnsafe(ref row, (nuint)(block * Vector512<T>.Count));
			var match = eq & p;
			var sum = match + p + hm;
			var shiftedMinus = sum ^ p ^ match;
			var notPlus = (sum | p | eq) & ~m;
			var x = eq | m;
			var shifted = (notPlus + notPlus) | hp;
			hp = notPlus >>> (Unsafe.SizeOf<T>() * 8 - 1);
			hm = (match | (p & ~sum)) >>> (Unsafe.SizeOf<T>() * 8 - 1);
			p = shiftedMinus | (shifted & ~x);
			m = x & ~shifted;
		}
	}

	readonly struct Myers256<T> : IMyers<T, Vector256<T>> where T : unmanaged
	{
		public static Vector256<T> Ones => Vector256<T>.AllBitsSet;

		[MethodImpl(MethodImplOptions.AggressiveInlining)]
		public static void Step(ref Vector256<T> p, ref Vector256<T> m, ref T row, int block,
			ref Vector256<T> hp, ref Vector256<T> hm)
		{
			var eq = Vector256.LoadUnsafe(ref row, (nuint)(block * Vector256<T>.Count));
			var match = eq & p;
			var sum = match + p + hm;
			var shiftedMinus = sum ^ p ^ match;
			var notPlus = (sum | p | eq) & ~m;
			var x = eq | m;
			var shifted = (notPlus + notPlus) | hp;
			hp = notPlus >>> (Unsafe.SizeOf<T>() * 8 - 1);
			hm = (match | (p & ~sum)) >>> (Unsafe.SizeOf<T>() * 8 - 1);
			p = shiftedMinus | (shifted & ~x);
			m = x & ~shifted;
		}
	}
}
