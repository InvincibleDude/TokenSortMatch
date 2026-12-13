using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TokenSortMatch;

/// <summary>A best-match result: the item index (into the constructor list) and its score.</summary>
public readonly record struct BestMatch(int ItemIndex, int Score);

/// <summary>
/// Precomputed index over a list of candidate items for fast token-sort best-matching.
///
/// Scores are exactly <see cref="TokenSort.Ratio"/> — no approximation is ever traded
/// for speed. Construction normalizes the items, sorts them by normalized length and
/// packs them into length buckets of transposed pattern bitmasks: items whose
/// normalized form fits 8/16/32/64 bits run a bit-parallel LCS (Hyyrö 2004) in
/// 8/16/32/64-bit SIMD lanes — 64/32/16/8 items per <see cref="Vector512{T}"/> pass on AVX-512
/// or 32/16/8/4 items per <see cref="Vector256{T}"/> pass on AVX2 (an equivalent scalar path
/// is used otherwise). Items whose normalized form exceeds 64 chars run a multi-block LCS,
/// eight or four items per pass in SIMD ulong lanes with Ukkonen diagonal banding when a
/// threshold or running best narrows the band (one item at a time without SIMD).
/// Groups of items are pruned with an exact length window and minimum-LCS filter against
/// the running best. Each bitmask table only has rows for the characters of its own items,
/// so memory follows the item text instead of (distinct characters) × (item count).
///
/// Instances are immutable and safe for concurrent use.
/// </summary>
public sealed partial class TokenSortIndex
{
	readonly int[] _sortedToOriginal;
	readonly ushort[] _charIdx;      // char -> global alphabet code; 0 = in no item
	readonly Bucket<byte> _b8;       // normalized length 1..8
	readonly Bucket<ushort> _b16;    // 9..16
	readonly Bucket<uint> _b32;      // 17..32
	readonly Bucket<ulong> _b64;     // 33..64 (or 1..64 without SIMD)
	readonly LongItem[] _longItems;  // normalized length > 64, scalar fallback path
	readonly LongGroup[] _longGroups; // normalized length > 64, 4 or 8 ulong lanes per pass
	readonly int _longLanes;
	readonly int _longStart;
	readonly int _maxBlocks;

	static bool UseVector512 =>
		Vector512.IsHardwareAccelerated && Avx512F.IsSupported && Avx512BW.IsSupported;

	/// <summary>
	/// Maximum rows × columns of one bucket segment table. A segment stops growing before
	/// it would pass this size. One lane group alone needs at most 513 × 64 cells under
	/// AVX-512 (257 × 32 under AVX2), so it always fits. Small alphabets get a few thousand
	/// items per segment; alphabets with thousands of characters get many small segments
	/// instead of one huge table.
	/// </summary>
	const int SegmentCells = 1 << 16;

	/// <summary>
	/// A length bucket: lane-transposed bitmasks for items whose LCS state fits the
	/// lane type <typeparamref name="T"/>. Column layout is padded to whole SIMD
	/// groups; zero-length pad lanes never score.
	/// </summary>
	sealed class Bucket<T> where T : unmanaged
	{
		public required Segment<T>[] Segments; // consecutive column ranges, in column order
		public required T[] LenMaskCol;   // per-lane initial state == length mask
		public required int[] ItemLenCol;
		public required int[] GroupMinLen;
		public required int[] GroupMaxLen;
		public required int SortedBase;   // first sorted-order index in this bucket
		public required int MinLen;
		public required int MaxLen;
	}

	/// <summary>
	/// Bucket columns [Col0, Col0 + Width) sharing one transposed bitmask table.
	/// <see cref="LocalOffset"/> maps a global alphabet code directly to its pre-multiplied
	/// table offset (<c>row * Width</c>), with 0 for characters absent from the segment.
	/// Because <c>rows * Width &lt;= SegmentCells (65536)</c> and <c>Width &gt;= 4</c>, every
	/// non-zero offset is at most 65532 and fits in a <see cref="ushort"/>.
	/// </summary>
	sealed class Segment<T> where T : unmanaged
	{
		public required int Col0;           // first bucket column; a multiple of the lane count
		public required int Width;          // column count; a multiple of the lane count
		public required int MinLen;         // shortest and longest item (items are length-sorted)
		public required int MaxLen;
		public required ushort[] LocalOffset; // global code -> row * Width (0 = absent)
		public required T[] PeqT;           // [row * Width + (col - Col0)]
	}

	sealed class LongItem
	{
		public required int OriginalIndex;
		public required int Length;
		public required int Blocks;
		public required int[] LocalOffset;  // global code -> row * Blocks (0 = absent)
		public required ulong[] Peq;        // [row * Blocks + block]
		public required ulong LastMask;
	}

	/// <summary>
	/// Four (AVX2) or eight (AVX-512) long items scored per pass in SIMD ulong lanes, with
	/// the multi-block carry chains carried per lane. Lanes past a lane's real block count
	/// stay all-ones pads (their bitmask rows are zero and block carries only propagate
	/// upward), so short lanes coexist with the group's longest item.
	/// </summary>
	sealed class LongGroup
	{
		public required int Blocks;         // max blocks across lanes
		public required int[] LocalOffset;  // global code -> row * Blocks * lanes (0 = absent)
		public required ulong[] PeqT;       // [(row * Blocks + block) * lanes + lane]
		public required ulong[] InitState;  // [block * lanes + lane]
		public required int[] Lengths;      // per lane; 0 = pad lane
		public required ulong[] LastMasks;  // per lane; LastBlockMask(Lengths[lane])
		public required int[] OriginalIndex;
		public required int MinLen;
		public required int MaxLen;
	}

	/// <summary>Number of items in the index.</summary>
	public int Count { get; }

	/// <summary>Builds an index over <paramref name="items"/>.</summary>
	/// <exception cref="ArgumentNullException"><paramref name="items"/> is null.</exception>
	/// <exception cref="ArgumentException">An element of <paramref name="items"/> is null.</exception>
	public TokenSortIndex(IReadOnlyList<string> items)
		: this(NormalizeItems(items, out var maxLength), maxLength, 65536) { }

	static string[] NormalizeItems(IReadOnlyList<string> items, out int maxItemLen)
	{
		ArgumentNullException.ThrowIfNull(items);
		var n = items.Count;
		var rawNorm = new string[n];
		var normalizer = new Normalizer();
		maxItemLen = 0;
		for (var i = 0; i < n; i++)
		{
			var s = items[i];
			if (s is null)
				throw new ArgumentException($"items[{i}] is null.", nameof(items));
			var len = normalizer.Normalize(s);
			rawNorm[i] = len == 0 ? string.Empty : new string(normalizer.Buffer, 0, len);
			if (len > maxItemLen) maxItemLen = len;
		}
		return rawNorm;
	}

	// Both metrics use the same sorted pattern masks. Only the input mapping differs.
	internal TokenSortIndex(string[] rawNorm, int maxItemLen, int alphabetSize)
	{
		var n = Count = rawNorm.Length;
		// Stable sort by normalized length (equal lengths preserve original order).
		int[] order;
		string[] itemsNorm;
		if (n <= 1)
		{
			order = n == 0 ? [] : [0];
			itemsNorm = rawNorm;
		}
		else if (maxItemLen <= 4096)
		{
			var counts = new int[maxItemLen + 1];
			for (var i = 0; i < n; i++)
				counts[rawNorm[i].Length]++;
			var sum = 0;
			for (var l = 0; l <= maxItemLen; l++)
			{
				var c = counts[l];
				counts[l] = sum;
				sum += c;
			}
			order = new int[n];
			itemsNorm = new string[n];
			for (var i = 0; i < n; i++)
			{
				var s = rawNorm[i];
				var dst = counts[s.Length]++;
				order[dst] = i;
				itemsNorm[dst] = s;
			}
		}
		else
		{
			order = Enumerable.Range(0, n).OrderBy(i => rawNorm[i].Length).ToArray();
			itemsNorm = new string[n];
			for (var t = 0; t < n; t++)
				itemsNorm[t] = rawNorm[order[t]];
		}
		_sortedToOriginal = order;

		// Partition (sorted by length): [0,bpStart) empty, [bpStart,bpEnd) bit-parallel,
		// [bpEnd,n) long items.
		var bpStart = 0;
		while (bpStart < n && itemsNorm[bpStart].Length == 0) bpStart++;
		var bpEnd = bpStart;
		while (bpEnd < n && itemsNorm[bpEnd].Length <= 64) bpEnd++;
		_longStart = bpEnd;

		_charIdx = new ushort[alphabetSize];
		var alpha = 1;
		for (var t = bpStart; t < n; t++)
			foreach (var c in itemsNorm[t])
				if (_charIdx[c] == 0)
					_charIdx[c] = (ushort)alpha++;

		// Without SIMD every <= 64-char item goes to the 64-bit bucket, whose scalar
		// path matches the vector recurrence exactly.
		var e8 = bpStart;
		var e16 = bpStart;
		var e32 = bpStart;
		if (Vector256.IsHardwareAccelerated)
		{
			while (e8 < bpEnd && itemsNorm[e8].Length <= 8) e8++;
			e16 = e8;
			while (e16 < bpEnd && itemsNorm[e16].Length <= 16) e16++;
			e32 = e16;
			while (e32 < bpEnd && itemsNorm[e32].Length <= 32) e32++;
		}
		_b8 = BuildBucket<byte>(itemsNorm, bpStart, e8, alpha);
		_b16 = BuildBucket<ushort>(itemsNorm, e8, e16, alpha);
		_b32 = BuildBucket<uint>(itemsNorm, e16, e32, alpha);
		_b64 = BuildBucket<ulong>(itemsNorm, e32, bpEnd, alpha);

		if (Vector256.IsHardwareAccelerated)
		{
			var longLanes = _longLanes = UseVector512 ? Vector512<ulong>.Count : Vector256<ulong>.Count;
			_longItems = [];
			_longGroups = new LongGroup[(n - bpEnd + longLanes - 1) / longLanes];
			for (var g = 0; g < _longGroups.Length; g++)
			{
				var start = bpEnd + g * longLanes;
				var laneCount = Math.Min(longLanes, n - start);
				// Items are length-sorted, so the last lane has the group's max blocks.
				var blocks = (itemsNorm[start + laneCount - 1].Length + 63) >> 6;
				var rowStride = blocks * longLanes;
				var (localOffset, rows) = LocalAlphabetInt(itemsNorm, start, start + laneCount, alpha, rowStride);
				var grp = new LongGroup
				{
					Blocks = blocks,
					LocalOffset = localOffset,
					PeqT = new ulong[checked(rows * rowStride)],
					InitState = new ulong[rowStride],
					Lengths = new int[longLanes],
					LastMasks = new ulong[longLanes],
					OriginalIndex = new int[longLanes],
					MinLen = itemsNorm[start].Length,
					MaxLen = itemsNorm[start + laneCount - 1].Length,
				};
				grp.InitState.AsSpan().Fill(ulong.MaxValue);
				for (var lane = 0; lane < laneCount; lane++)
				{
					var s = itemsNorm[start + lane];
					var lastMask = TokenSort.LastBlockMask(s.Length);
					grp.Lengths[lane] = s.Length;
					grp.LastMasks[lane] = lastMask;
					grp.OriginalIndex[lane] = order[start + lane];
					// Pad blocks past a lane's last stay all-ones: their peq rows are zero
					// and upward carries never feed back into real blocks.
					grp.InitState[(((s.Length + 63) >> 6) - 1) * longLanes + lane] = lastMask;
					for (var j = 0; j < s.Length; j++)
						grp.PeqT[localOffset[_charIdx[s[j]]] + (j >> 6) * longLanes + lane] |= 1UL << (j & 63);
				}
				_longGroups[g] = grp;
				_maxBlocks = Math.Max(_maxBlocks, blocks);
			}
		}
		else
		{
			_longLanes = 1;
			_longGroups = [];
			_longItems = new LongItem[n - bpEnd];
			for (var t = bpEnd; t < n; t++)
			{
				var s = itemsNorm[t];
				var blocks = (s.Length + 63) >> 6;
				var (localOffset, rows) = LocalAlphabetInt(itemsNorm, t, t + 1, alpha, blocks);
				var peq = new ulong[checked(rows * blocks)];
				for (var j = 0; j < s.Length; j++)
					peq[localOffset[_charIdx[s[j]]] + (j >> 6)] |= 1UL << (j & 63);
				_longItems[t - bpEnd] = new LongItem
				{
					OriginalIndex = order[t],
					Length = s.Length,
					Blocks = blocks,
					LocalOffset = localOffset,
					Peq = peq,
					LastMask = TokenSort.LastBlockMask(s.Length),
				};
				_maxBlocks = Math.Max(_maxBlocks, blocks);
			}
		}
	}

	Bucket<T> BuildBucket<T>(string[] itemsNorm, int start, int end, int alpha) where T : unmanaged, IBinaryInteger<T>
	{
		var lanes = UseVector512 ? Vector512<T>.Count : Vector256<T>.Count;
		var width = (end - start + lanes - 1) / lanes * lanes;
		var groups = width / lanes;
		var lenMaskCol = new T[width];
		var itemLenCol = new int[width];
		for (var t = start; t < end; t++)
		{
			var len = itemsNorm[t].Length;
			itemLenCol[t - start] = len;
			lenMaskCol[t - start] = T.CreateTruncating(LaneMask(len));
		}
		// Lanes ascend within a group (items are length-sorted; zero pads only at the tail).
		var groupMinLen = new int[groups];
		var groupMaxLen = new int[groups];
		for (var g = 0; g < groups; g++)
		{
			groupMinLen[g] = itemLenCol[g * lanes];
			var mx = 0;
			for (var lane = 0; lane < lanes; lane++)
				mx = Math.Max(mx, itemLenCol[g * lanes + lane]);
			groupMaxLen[g] = mx;
		}

		return new Bucket<T>
		{
			Segments = BuildSegments<T>(itemsNorm, start, end, alpha, lanes, width),
			LenMaskCol = lenMaskCol,
			ItemLenCol = itemLenCol,
			GroupMinLen = groupMinLen,
			GroupMaxLen = groupMaxLen,
			SortedBase = start,
			MinLen = end > start ? itemsNorm[start].Length : int.MaxValue,
			MaxLen = end > start ? itemsNorm[end - 1].Length : -1,
		};
	}

	Segment<T>[] BuildSegments<T>(string[] itemsNorm, int start, int end, int alpha, int lanes, int width)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (width == 0) return [];
		// The global alphabet bounds the row count. If it fits, skip both sizing scans.
		if ((long)alpha * width <= SegmentCells)
			return [BuildSegment<T>(itemsNorm, start, end, 0, width, alpha)];

		var groups = width / lanes;
		// Grow each segment one lane group at a time while rows x width stays within
		// SegmentCells; rows = 1 (the zero row) + distinct characters in the segment.
		var segments = new List<Segment<T>>();
		var segmentOf = new int[alpha]; // last segment number (1-based) that took each code
		var groupOf = new int[alpha];   // last group number (1-based) that counted each code
		int segment = 1, first = 0, rows = 1;
		for (var g = 0; g < groups; g++)
		{
			var lo = start + g * lanes;
			var hi = Math.Min(end, lo + lanes);
			var added = 0;
			for (var t = lo; t < hi; t++)
				foreach (var c in itemsNorm[t])
				{
					var code = _charIdx[c];
					if (segmentOf[code] != segment && groupOf[code] != g + 1)
					{
						groupOf[code] = g + 1;
						added++;
					}
				}
			if (g > first && (long)(rows + added) * ((g + 1 - first) * lanes) > SegmentCells)
			{
				segments.Add(BuildSegment<T>(itemsNorm, start, end, first * lanes, g * lanes, alpha));
				segment++;
				first = g;
				rows = 1;
			}
			for (var t = lo; t < hi; t++)
				foreach (var c in itemsNorm[t])
				{
					var code = _charIdx[c];
					if (segmentOf[code] != segment)
					{
						segmentOf[code] = segment;
						rows++;
					}
				}
		}
		segments.Add(BuildSegment<T>(itemsNorm, start, end, first * lanes, width, alpha));
		return [.. segments];
	}

	/// <summary>
	/// Table for bucket columns [<paramref name="col0"/>, <paramref name="col1"/>) of the
	/// bucket whose first sorted item is <paramref name="start"/>.
	/// </summary>
	Segment<T> BuildSegment<T>(string[] itemsNorm, int start, int end, int col0, int col1, int alpha)
		where T : unmanaged, IBinaryInteger<T>
	{
		var last = Math.Min(end, start + col1);
		var width = col1 - col0;
		var (localOffset, rows) = LocalAlphabetUShort(itemsNorm, start + col0, last, alpha, width);
		var peq = new T[rows * width];
		for (var t = start + col0; t < last; t++)
		{
			var s = itemsNorm[t];
			var col = t - start - col0;
			for (var j = 0; j < s.Length; j++)
				peq[localOffset[_charIdx[s[j]]] + col] |= T.CreateTruncating(1UL << j);
		}
		return new Segment<T>
		{
			Col0 = col0,
			Width = width,
			MinLen = itemsNorm[start + col0].Length,
			MaxLen = itemsNorm[last - 1].Length,
			LocalOffset = localOffset,
			PeqT = peq,
		};
	}

	/// <summary>
	/// Numbers the distinct characters of sorted items [start, end) as pre-multiplied table
	/// offsets <c>row * stride</c> (0 for absent characters). Once all global codes have
	/// a row, scanning the remaining characters cannot add any entries.
	/// </summary>
	(ushort[] LocalOffset, int Rows) LocalAlphabetUShort(string[] itemsNorm, int start, int end, int alpha, int stride)
	{
		var localOffset = new ushort[alpha];
		// A segment covering the entire index already has dense codes in first-seen order.
		if (start == 0 && end == Count)
		{
			for (var code = 1; code < alpha; code++) localOffset[code] = checked((ushort)(code * stride));
			return (localOffset, alpha);
		}
		var rows = 1;
		var nextOff = stride;
		for (var t = start; t < end; t++)
			foreach (var c in itemsNorm[t])
			{
				ref var off = ref localOffset[_charIdx[c]];
				if (off == 0)
				{
					off = checked((ushort)nextOff);
					nextOff += stride;
					if (++rows == alpha) return (localOffset, rows);
				}
			}
		return (localOffset, rows);
	}

	(int[] LocalOffset, int Rows) LocalAlphabetInt(string[] itemsNorm, int start, int end, int alpha, int stride)
	{
		var localOffset = new int[alpha];
		var rows = 1;
		var nextOff = stride;
		for (var t = start; t < end; t++)
			foreach (var c in itemsNorm[t])
			{
				ref var off = ref localOffset[_charIdx[c]];
				if (off == 0)
				{
					off = nextOff;
					nextOff = checked(nextOff + stride);
					if (++rows == alpha) return (localOffset, rows);
				}
			}
		return (localOffset, rows);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static ulong LaneMask(int len) => len == 64 ? ulong.MaxValue : (1UL << len) - 1;

	/// <summary>
	/// Finds an item with the highest <see cref="TokenSort.Ratio"/> against
	/// <paramref name="query"/>, or null if no item reaches <paramref name="threshold"/>.
	/// Ties return one deterministic best-scoring item.
	/// </summary>
	/// <exception cref="ArgumentNullException"><paramref name="query"/> is null.</exception>
	public BestMatch? FindBest(string query, int threshold)
	{
		ArgumentNullException.ThrowIfNull(query);
		var (score, index) = FindBestCore(query, threshold, GetWorker());
		return score >= threshold && index >= 0 ? new BestMatch(index, score) : null;
	}

	/// <summary>
	/// Batch variant of <see cref="FindBest"/>; scores all queries in parallel.
	/// <c>result[i]</c> is the best score of <c>queries[i]</c> if it reaches
	/// <paramref name="threshold"/>, else -1.
	/// </summary>
	/// <exception cref="ArgumentNullException"><paramref name="queries"/> is null.</exception>
	/// <exception cref="ArgumentException">An element of <paramref name="queries"/> is null.</exception>
	public int[] FindBestScores(IReadOnlyList<string> queries, int threshold)
	{
		ArgumentNullException.ThrowIfNull(queries);
		var m = queries.Count;
		if (queries is string[] arr)
		{
			for (var i = 0; i < m; i++)
				if (arr[i] is null)
					throw new ArgumentException($"queries[{i}] is null.", nameof(queries));

			var bestArr = new int[m];
			ParallelChunks(m, (lo, hi) =>
			{
				var worker = GetWorker();
				for (var i = lo; i < hi; i++)
				{
					var (score, _) = FindBestCore(arr[i], threshold, worker);
					bestArr[i] = score >= threshold ? score : -1;
				}
			});
			return bestArr;
		}

		for (var i = 0; i < m; i++)
			if (queries[i] is null)
				throw new ArgumentException($"queries[{i}] is null.", nameof(queries));

		var best = new int[m];
		ParallelChunks(m, (lo, hi) =>
		{
			var worker = GetWorker();
			for (var i = lo; i < hi; i++)
			{
				var (score, _) = FindBestCore(queries[i], threshold, worker);
				best[i] = score >= threshold ? score : -1;
			}
		});
		return best;
	}

	/// <summary>
	/// Static contiguous chunking: one lock-free range per work item instead of
	/// Partitioner.Create's shared-enumerator grabbing, whose contention dominates
	/// batch runtime for cheap per-query work.
	/// </summary>
	static void ParallelChunks(int m, Action<int, int> body)
	{
		var chunks = Math.Min(Environment.ProcessorCount * 2, (m + 63) / 64);
		if (chunks <= 1)
		{
			body(0, m);
			return;
		}
		Parallel.For(0, chunks, c =>
			body((int)((long)m * c / chunks), (int)((long)m * (c + 1) / chunks)));
	}

	/// <summary>Batch variant of <see cref="FindBest"/> returning matches with item indices.</summary>
	/// <exception cref="ArgumentNullException"><paramref name="queries"/> is null.</exception>
	/// <exception cref="ArgumentException">An element of <paramref name="queries"/> is null.</exception>
	public BestMatch?[] FindBestMatches(IReadOnlyList<string> queries, int threshold)
	{
		ArgumentNullException.ThrowIfNull(queries);
		var m = queries.Count;
		if (queries is string[] arr)
		{
			for (var i = 0; i < m; i++)
				if (arr[i] is null)
					throw new ArgumentException($"queries[{i}] is null.", nameof(queries));

			var bestArr = new BestMatch?[m];
			ParallelChunks(m, (lo, hi) =>
			{
				var worker = GetWorker();
				for (var i = lo; i < hi; i++)
				{
					var (score, index) = FindBestCore(arr[i], threshold, worker);
					bestArr[i] = score >= threshold && index >= 0 ? new BestMatch(index, score) : null;
				}
			});
			return bestArr;
		}

		for (var i = 0; i < m; i++)
			if (queries[i] is null)
				throw new ArgumentException($"queries[{i}] is null.", nameof(queries));

		var best = new BestMatch?[m];
		ParallelChunks(m, (lo, hi) =>
		{
			var worker = GetWorker();
			for (var i = lo; i < hi; i++)
			{
				var (score, index) = FindBestCore(queries[i], threshold, worker);
				best[i] = score >= threshold && index >= 0 ? new BestMatch(index, score) : null;
			}
		});
		return best;
	}

	/// <summary>
	/// Scores <paramref name="query"/> against every item. <c>result[i]</c> is
	/// <see cref="TokenSort.Ratio"/>(query, items[i]) if it reaches
	/// <paramref name="threshold"/>, else -1; with a threshold of 0 or less every item gets
	/// its score.
	/// </summary>
	/// <remarks>
	/// Runs on the calling thread. Groups of items whose lengths cannot reach the threshold
	/// are skipped without scoring, so a higher threshold is faster.
	/// </remarks>
	/// <exception cref="ArgumentNullException"><paramref name="query"/> is null.</exception>
	public int[] ScoreAll(string query, int threshold)
	{
		var scores = new int[Count];
		ScoreAll(query, threshold, scores);
		return scores;
	}

	/// <summary>
	/// Allocation-free variant of <see cref="ScoreAll(string, int)"/>: writes the score of
	/// item i to <c>scores[i]</c> for every i below <see cref="Count"/> and leaves the rest
	/// of <paramref name="scores"/> unchanged.
	/// </summary>
	/// <exception cref="ArgumentNullException"><paramref name="query"/> is null.</exception>
	/// <exception cref="ArgumentException"><paramref name="scores"/> is shorter than <see cref="Count"/>.</exception>
	public void ScoreAll(string query, int threshold, Span<int> scores)
	{
		ArgumentNullException.ThrowIfNull(query);
		if (scores.Length < Count)
			throw new ArgumentException(
				$"scores has {scores.Length} elements; the index has {Count} items.", nameof(scores));

		scores = scores[..Count];
		// Pairs with an empty side score 0: empty items, and every item for an empty query.
		scores.Fill(threshold > 0 ? -1 : 0);
		var worker = GetWorker();
		var l1 = worker.Normalize(query, _charIdx);
		if (l1 == 0) return;

		// The bar never rises: every item at or above the threshold keeps its own score.
		var b = threshold > 0 ? threshold - 1 : -1;
		var (minL2, maxL2) = TokenSort.ValidLengthRange(l1, b);
		if (minL2 > maxL2) return;

		if (UseVector512)
		{
			if (_b8.MaxLen >= minL2 && _b8.MinLen <= maxL2)
				ScoreVector512(_b8, worker, l1, b, minL2, maxL2, scores);
			if (_b16.MaxLen >= minL2 && _b16.MinLen <= maxL2)
				ScoreVector512(_b16, worker, l1, b, minL2, maxL2, scores);
			if (_b32.MaxLen >= minL2 && _b32.MinLen <= maxL2)
				ScoreVector512(_b32, worker, l1, b, minL2, maxL2, scores);
			if (_b64.MaxLen >= minL2 && _b64.MinLen <= maxL2)
				ScoreVector512(_b64, worker, l1, b, minL2, maxL2, scores);
		}
		else if (Vector256.IsHardwareAccelerated)
		{
			if (_b8.MaxLen >= minL2 && _b8.MinLen <= maxL2)
				ScoreVector256(_b8, worker, l1, b, minL2, maxL2, scores);
			if (_b16.MaxLen >= minL2 && _b16.MinLen <= maxL2)
				ScoreVector256(_b16, worker, l1, b, minL2, maxL2, scores);
			if (_b32.MaxLen >= minL2 && _b32.MinLen <= maxL2)
				ScoreVector256(_b32, worker, l1, b, minL2, maxL2, scores);
			if (_b64.MaxLen >= minL2 && _b64.MinLen <= maxL2)
				ScoreVector256(_b64, worker, l1, b, minL2, maxL2, scores);
		}
		else
		{
			if (_b64.MaxLen >= minL2 && _b64.MinLen <= maxL2)
				ScoreScalar(_b64, worker, l1, b, minL2, maxL2, scores);
		}

		if (_longGroups.Length > 0)
			ScoreLongGroups(worker, l1, b, minL2, maxL2, scores);
		if (_longItems.Length > 0)
		{
			foreach (var item in _longItems)
			{
				if (item.Length < minL2) continue;
				if (item.Length > maxL2) break;
				var score = TokenSort.ScoreFromLcs(l1, item.Length, LcsLong(item, worker, l1, b));
				if (score > b) scores[item.OriginalIndex] = score;
			}
		}
	}

	(int Score, int Index) FindBestCore(string query, int threshold, Worker worker)
	{
		// Scores are never negative, so any threshold <= 0 behaves like "best always
		// qualifies"; clamping also avoids overflow for extreme thresholds.
		var b = threshold > 0 ? threshold - 1 : -1;
		var bestIdx = -1;
		var l1 = worker.Normalize(query, _charIdx);
		if (l1 > 0)
		{
			var (minL2, maxL2) = TokenSort.ValidLengthRange(l1, b);
			if (minL2 <= maxL2)
			{
				if (Vector256.IsHardwareAccelerated)
				{
					// Visit buckets closest to l1 first so the running best climbs quickly
					// and prunes distant lengths even when threshold == 0.
					if (l1 <= 8)
					{
						if (TryScanBucket(_b8, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b16, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b32, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (_longGroups.Length > 0) ScanLongGroups(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
					else if (l1 <= 12)
					{
						if (TryScanBucket(_b16, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b8, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b32, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (_longGroups.Length > 0) ScanLongGroups(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
					else if (l1 <= 16)
					{
						if (TryScanBucket(_b16, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b32, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b8, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (_longGroups.Length > 0) ScanLongGroups(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
					else if (l1 <= 24)
					{
						if (TryScanBucket(_b32, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b16, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b8, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (_longGroups.Length > 0) ScanLongGroups(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
					else if (l1 <= 32)
					{
						if (TryScanBucket(_b32, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b16, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b8, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (_longGroups.Length > 0) ScanLongGroups(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
					else if (l1 <= 48)
					{
						if (TryScanBucket(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b32, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (_longGroups.Length > 0 && ScanLongGroups(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b16, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						TryScanBucket(_b8, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
					else if (l1 <= 64)
					{
						if (TryScanBucket(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (_longGroups.Length > 0 && ScanLongGroups(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b32, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b16, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						TryScanBucket(_b8, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
					else
					{
						if (_longGroups.Length > 0 && ScanLongGroups(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b32, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						if (TryScanBucket(_b16, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)) goto Done;
						TryScanBucket(_b8, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
				}
				else
				{
					if (l1 <= 64)
					{
						if (_b64.MaxLen >= minL2 && _b64.MinLen <= maxL2 &&
							ScanScalar(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2))
							goto Done;
						if (_longItems.Length > 0)
							ScanLongItems(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
					else
					{
						if (_longItems.Length > 0 &&
							ScanLongItems(worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2))
							goto Done;
						if (_b64.MaxLen >= minL2 && _b64.MinLen <= maxL2)
							ScanScalar(_b64, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
					}
				}
			}
		}
	Done:
		if (b < 0 && Count > 0)
		{
			// No pair was scored (empty query, or only empty items): every score is 0.
			b = 0;
			bestIdx = 0;
		}
		return (b, bestIdx);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	bool TryScanBucket<T>(Bucket<T> bkt, Worker worker, int l1, ref int b, ref int bestIdx, ref int minL2, ref int maxL2)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (bkt.MaxLen < minL2 || bkt.MinLen > maxL2) return false;
		return UseVector512
			? ScanVector512(bkt, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2)
			: ScanVector256(bkt, worker, l1, ref b, ref bestIdx, ref minL2, ref maxL2);
	}

	bool ScanLongItems(Worker worker, int l1, ref int b, ref int bestIdx, ref int minL2, ref int maxL2)
	{
		var items = _longItems;
		var mid = 0;
		while (mid < items.Length && items[mid].Length < l1) mid++;
		for (var i = mid; i < items.Length; i++)
		{
			var item = items[i];
			if (item.Length > maxL2) break;
			if (item.Length < minL2) continue;
			var score = TokenSort.ScoreFromLcs(l1, item.Length, LcsLong(item, worker, l1, b));
			if (score > b)
			{
				b = score;
				bestIdx = item.OriginalIndex;
				if (b == 100) return true;
				(minL2, maxL2) = TokenSort.ValidLengthRange(l1, b);
			}
		}
		for (var i = mid - 1; i >= 0; i--)
		{
			var item = items[i];
			if (item.Length < minL2) break;
			if (item.Length > maxL2) continue;
			var score = TokenSort.ScoreFromLcs(l1, item.Length, LcsLong(item, worker, l1, b));
			if (score > b)
			{
				b = score;
				bestIdx = item.OriginalIndex;
				if (b == 100) return true;
				(minL2, maxL2) = TokenSort.ValidLengthRange(l1, b);
			}
		}
		return false;
	}

	// =========================================================================
	// Vector512 (AVX-512) short-item paths: 64 byte / 32 ushort / 16 uint / 8 ulong lanes
	// =========================================================================

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static Vector512<byte> PopCountBytes512(Vector512<byte> bytes, Vector512<byte> nibbleLut, Vector512<byte> lowNibble)
	{
		var lo = Avx512BW.Shuffle(nibbleLut, bytes & lowNibble);
		var hi = Avx512BW.Shuffle(nibbleLut, Vector512.ShiftRightLogical(bytes.AsUInt16(), 4).AsByte() & lowNibble);
		return lo + hi;
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static Vector512<short> PopCount16_512(Vector512<byte> popBytes) =>
		Avx512BW.MultiplyAddAdjacent(popBytes, Vector512.Create((sbyte)1));

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static Vector512<int> PopCount32_512(Vector512<byte> popBytes) =>
		Avx512BW.MultiplyAddAdjacent(
			Avx512BW.MultiplyAddAdjacent(popBytes, Vector512.Create((sbyte)1)),
			Vector512.Create((short)1));

	bool ScanVector512<T>(Bucket<T> bkt, Worker worker, int l1, ref int bRef, ref int bestIdxRef, ref int minL2Ref, ref int maxL2Ref)
		where T : unmanaged, IBinaryInteger<T>
	{
		var lanes = Vector512<T>.Count;
		var segments = bkt.Segments;
		var segCount = segments.Length;
		if (segCount == 0) return false;

		var localB = bRef;
		var localBest = bestIdxRef;
		var minL2 = minL2Ref;
		var maxL2 = maxL2Ref;
		var threshMul = 2 * localB + 1;

		ref var lenMask0 = ref MemoryMarshal.GetArrayDataReference(bkt.LenMaskCol);
		ref var itemLen0 = ref MemoryMarshal.GetArrayDataReference(bkt.ItemLenCol);
		ref var grpMin0 = ref MemoryMarshal.GetArrayDataReference(bkt.GroupMinLen);
		ref var grpMax0 = ref MemoryMarshal.GetArrayDataReference(bkt.GroupMaxLen);
		ref var sortedToOrig0 = ref MemoryMarshal.GetArrayDataReference(_sortedToOriginal);
		var sortedBase = bkt.SortedBase;

		var nibbleLut = Vector512.Create(
			(byte)0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
			0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
			0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
			0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
		var lowNibble = Vector512.Create((byte)0x0F);

		var midSeg = 0;
		while (midSeg < segCount && segments[midSeg].MaxLen < l1) midSeg++;
		if (midSeg == segCount) midSeg = segCount - 1;

		for (var dir = 0; dir < 2; dir++)
		{
			var segIdx = dir == 0 ? midSeg : midSeg - 1;
			var segStep = dir == 0 ? 1 : -1;
			for (; (uint)segIdx < (uint)segCount; segIdx += segStep)
			{
				var seg = segments[segIdx];
				if (dir == 0)
				{
					if (seg.MinLen > maxL2) break;
					if (seg.MaxLen < minL2) continue;
				}
				else
				{
					if (seg.MaxLen < minL2) break;
					if (seg.MinLen > maxL2) continue;
				}

				var active = worker.Premultiply(seg.LocalOffset, l1, out var offsets);
				if (active == 0 && localB >= 0) continue;
				if (active < l1 && localB >= 0)
				{
					var l2a = active < seg.MinLen ? seg.MinLen : active > seg.MaxLen ? seg.MaxLen : active;
					if (TokenSort.ScoreFromLcs(l1, l2a, active < l2a ? active : l2a) <= localB) continue;
				}

				ref var peq0 = ref MemoryMarshal.GetArrayDataReference(seg.PeqT);
				ref var off0 = ref MemoryMarshal.GetArrayDataReference(offsets);
				var gStart = seg.Col0 / lanes;
				var gEnd = (seg.Col0 + seg.Width) / lanes;

				var gLo = gStart;
				while (gLo < gEnd && Unsafe.Add(ref grpMax0, gLo) < minL2) gLo++;
				var gHi = gEnd;
				while (gHi > gLo && Unsafe.Add(ref grpMin0, gHi - 1) > maxL2) gHi--;
				if (gLo >= gHi) continue;

				var gMid = gLo;
				while (gMid < gHi && Unsafe.Add(ref grpMax0, gMid) < l1) gMid++;

				for (var g = gMid; g < gHi;)
				{
					var gMin = Unsafe.Add(ref grpMin0, g);
					if (gMin > maxL2) break;
					var gMax = Unsafe.Add(ref grpMax0, g);
					if (gMax < minL2) { g++; continue; }

					var col0 = g * lanes;
					var local = col0 - seg.Col0;
					if (g + 2 < gHi && Unsafe.Add(ref grpMin0, g + 2) <= maxL2)
					{
						var col1 = col0 + lanes;
						var col2 = col1 + lanes;
						var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var init1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
						var init2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col2));
						var s0 = init0;
						var s1 = init1;
						var s2 = init2;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
						ref var peqCol2 = ref Unsafe.Add(ref peqCol1, lanes);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var off = offCur;
							offCur = ref Unsafe.Add(ref offCur, 1);
							var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
							var m1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
							var m2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol2, off));
							var u0 = s0 & m0;
							var u1 = s1 & m1;
							var u2 = s2 & m2;
							s0 = (s0 + u0) | (s0 - u0);
							s1 = (s1 + u1) | (s1 - u1);
							s2 = (s2 + u2) | (s2 - u2);
						}

						var matched0 = Vector512.AndNot(init0, s0);
						var matched1 = Vector512.AndNot(init1, s1);
						var matched2 = Vector512.AndNot(init2, s2);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
						if (EvalThreeGroups512(matched0, matched1, matched2, col0, col1, col2,
							gMin, gMax, Unsafe.Add(ref grpMin0, g + 1), Unsafe.Add(ref grpMax0, g + 1),
							Unsafe.Add(ref grpMin0, g + 2), Unsafe.Add(ref grpMax0, g + 2),
							minLcs, l1, sortedBase, ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g += 3;
					}
					else if (g + 1 < gHi && Unsafe.Add(ref grpMin0, g + 1) <= maxL2)
					{
						var col1 = col0 + lanes;
						var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var init1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
						var s0 = init0;
						var s1 = init1;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var off = offCur;
							offCur = ref Unsafe.Add(ref offCur, 1);
							var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
							var m1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
							var u0 = s0 & m0;
							var u1 = s1 & m1;
							s0 = (s0 + u0) | (s0 - u0);
							s1 = (s1 + u1) | (s1 - u1);
						}

						var matched0 = Vector512.AndNot(init0, s0);
						var matched1 = Vector512.AndNot(init1, s1);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
						if (EvalTwoGroups512(matched0, matched1, col0, col1,
							gMin, gMax, Unsafe.Add(ref grpMin0, g + 1), Unsafe.Add(ref grpMax0, g + 1),
							minLcs, l1, sortedBase, ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g += 2;
					}
					else
					{
						var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var s0 = init0;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, offCur));
							offCur = ref Unsafe.Add(ref offCur, 1);
							var u0 = s0 & m0;
							s0 = (s0 + u0) | (s0 - u0);
						}

						var matched0 = Vector512.AndNot(init0, s0);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
						if (EvalOneGroup512(matched0, col0, gMin, gMax, minLcs, l1, sortedBase,
							ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g++;
					}
				}

				for (var g = gMid - 1; g >= gLo;)
				{
					var gMax = Unsafe.Add(ref grpMax0, g);
					if (gMax < minL2) break;
					var gMin = Unsafe.Add(ref grpMin0, g);
					if (gMin > maxL2) { g--; continue; }

					if (g - 2 >= gLo && Unsafe.Add(ref grpMax0, g - 2) >= minL2)
					{
						var g0 = g - 2;
						var col0 = g0 * lanes;
						var col1 = col0 + lanes;
						var col2 = col1 + lanes;
						var local = col0 - seg.Col0;
						var g0Min = Unsafe.Add(ref grpMin0, g0);

						var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var init1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
						var init2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col2));
						var s0 = init0;
						var s1 = init1;
						var s2 = init2;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
						ref var peqCol2 = ref Unsafe.Add(ref peqCol1, lanes);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var off = offCur;
							offCur = ref Unsafe.Add(ref offCur, 1);
							var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
							var m1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
							var m2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol2, off));
							var u0 = s0 & m0;
							var u1 = s1 & m1;
							var u2 = s2 & m2;
							s0 = (s0 + u0) | (s0 - u0);
							s1 = (s1 + u1) | (s1 - u1);
							s2 = (s2 + u2) | (s2 - u2);
						}

						var matched0 = Vector512.AndNot(init0, s0);
						var matched1 = Vector512.AndNot(init1, s1);
						var matched2 = Vector512.AndNot(init2, s2);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + g0Min) + 399) / 400;
						if (EvalThreeGroups512(matched0, matched1, matched2, col0, col1, col2,
							g0Min, Unsafe.Add(ref grpMax0, g0),
							Unsafe.Add(ref grpMin0, g0 + 1), Unsafe.Add(ref grpMax0, g0 + 1),
							gMin, gMax, minLcs, l1, sortedBase, ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g -= 3;
					}
					else if (g - 1 >= gLo && Unsafe.Add(ref grpMax0, g - 1) >= minL2)
					{
						var g0 = g - 1;
						var col0 = g0 * lanes;
						var col1 = col0 + lanes;
						var local = col0 - seg.Col0;
						var g0Min = Unsafe.Add(ref grpMin0, g0);
						var g0Max = Unsafe.Add(ref grpMax0, g0);

						var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var init1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
						var s0 = init0;
						var s1 = init1;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var off = offCur;
							offCur = ref Unsafe.Add(ref offCur, 1);
							var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
							var m1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
							var u0 = s0 & m0;
							var u1 = s1 & m1;
							s0 = (s0 + u0) | (s0 - u0);
							s1 = (s1 + u1) | (s1 - u1);
						}

						var matched0 = Vector512.AndNot(init0, s0);
						var matched1 = Vector512.AndNot(init1, s1);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + g0Min) + 399) / 400;
						if (EvalTwoGroups512(matched0, matched1, col0, col1, g0Min, g0Max, gMin, gMax, minLcs, l1, sortedBase,
							ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g -= 2;
					}
					else
					{
						var col0 = g * lanes;
						var local = col0 - seg.Col0;
						var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var s0 = init0;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, offCur));
							offCur = ref Unsafe.Add(ref offCur, 1);
							var u0 = s0 & m0;
							s0 = (s0 + u0) | (s0 - u0);
						}

						var matched0 = Vector512.AndNot(init0, s0);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
						if (EvalOneGroup512(matched0, col0, gMin, gMax, minLcs, l1, sortedBase,
							ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g--;
					}
				}
			}
		}

		bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
		return false;
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static bool EvalOneGroup512<T>(
		Vector512<T> matched, int col0, int gMin, int gMax, int minLcs, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		Vector512<byte> nibbleLut, Vector512<byte> lowNibble,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (typeof(T) == typeof(byte))
		{
			var pop8 = PopCountBytes512(matched.AsByte(), nibbleLut, lowNibble).AsSByte();
			var hitMask = Vector512.GreaterThan(pop8, Vector512.Create((sbyte)(minLcs - 1))).ExtractMostSignificantBits();
			if (hitMask == 0) return false;
			return ScoreHits512Byte(pop8, hitMask, col0, gMin, gMax, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		if (typeof(T) == typeof(ushort))
		{
			var pop16 = PopCount16_512(PopCountBytes512(matched.AsByte(), nibbleLut, lowNibble));
			var hitMask = Vector512.GreaterThan(pop16, Vector512.Create((short)(minLcs - 1))).ExtractMostSignificantBits();
			if (hitMask == 0) return false;
			return ScoreHits512UShort(pop16, hitMask, col0, gMin, gMax, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		if (typeof(T) == typeof(uint))
		{
			var pop32 = PopCount32_512(PopCountBytes512(matched.AsByte(), nibbleLut, lowNibble));
			var hitMask = Vector512.GreaterThan(pop32, Vector512.Create(minLcs - 1)).ExtractMostSignificantBits();
			if (hitMask == 0) return false;
			return ScoreHits512UInt(pop32, hitMask, col0, gMin, gMax, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		{
			var pop64 = Avx512BW.SumAbsoluteDifferences(PopCountBytes512(matched.AsByte(), nibbleLut, lowNibble), Vector512<byte>.Zero).AsInt64();
			var hitMask = Vector512.GreaterThan(pop64, Vector512.Create((long)(minLcs - 1))).ExtractMostSignificantBits();
			if (hitMask == 0) return false;
			return ScoreHits512ULong(pop64, hitMask, col0, gMin, gMax, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static bool EvalTwoGroups512<T>(
		Vector512<T> matched0, Vector512<T> matched1, int col0, int col1,
		int g0Min, int g0Max, int g1Min, int g1Max, int minLcs, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		Vector512<byte> nibbleLut, Vector512<byte> lowNibble,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (typeof(T) == typeof(byte))
		{
			var pop0 = PopCountBytes512(matched0.AsByte(), nibbleLut, lowNibble).AsSByte();
			var pop1 = PopCountBytes512(matched1.AsByte(), nibbleLut, lowNibble).AsSByte();
			var thresh = Vector512.Create((sbyte)(minLcs - 1));
			if (Vector512.GreaterThan(Vector512.Max(pop0, pop1), thresh).ExtractMostSignificantBits() == 0)
				return false;
			return ScoreTwoHits512Byte(pop0, pop1, thresh, col0, col1, g0Min, g0Max, g1Min, g1Max, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		if (typeof(T) == typeof(ushort))
		{
			var pop0 = PopCount16_512(PopCountBytes512(matched0.AsByte(), nibbleLut, lowNibble));
			var pop1 = PopCount16_512(PopCountBytes512(matched1.AsByte(), nibbleLut, lowNibble));
			var thresh = Vector512.Create((short)(minLcs - 1));
			if (Vector512.GreaterThan(Vector512.Max(pop0, pop1), thresh).ExtractMostSignificantBits() == 0)
				return false;
			return ScoreTwoHits512UShort(pop0, pop1, thresh, col0, col1, g0Min, g0Max, g1Min, g1Max, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		if (typeof(T) == typeof(uint))
		{
			var pop0 = PopCount32_512(PopCountBytes512(matched0.AsByte(), nibbleLut, lowNibble));
			var pop1 = PopCount32_512(PopCountBytes512(matched1.AsByte(), nibbleLut, lowNibble));
			var thresh = Vector512.Create(minLcs - 1);
			if (Vector512.GreaterThan(Vector512.Max(pop0, pop1), thresh).ExtractMostSignificantBits() == 0)
				return false;
			return ScoreTwoHits512UInt(pop0, pop1, thresh, col0, col1, g0Min, g0Max, g1Min, g1Max, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		{
			var pop0 = Avx512BW.SumAbsoluteDifferences(PopCountBytes512(matched0.AsByte(), nibbleLut, lowNibble), Vector512<byte>.Zero).AsInt64();
			var pop1 = Avx512BW.SumAbsoluteDifferences(PopCountBytes512(matched1.AsByte(), nibbleLut, lowNibble), Vector512<byte>.Zero).AsInt64();
			var thresh = Vector512.Create((long)(minLcs - 1));
			if (Vector512.GreaterThan(Vector512.Max(pop0, pop1), thresh).ExtractMostSignificantBits() == 0)
				return false;
			return ScoreTwoHits512ULong(pop0, pop1, thresh, col0, col1, g0Min, g0Max, g1Min, g1Max, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static bool EvalThreeGroups512<T>(
		Vector512<T> matched0, Vector512<T> matched1, Vector512<T> matched2,
		int col0, int col1, int col2,
		int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max, int minLcs, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		Vector512<byte> nibbleLut, Vector512<byte> lowNibble,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (typeof(T) == typeof(byte))
		{
			var pop0 = PopCountBytes512(matched0.AsByte(), nibbleLut, lowNibble).AsSByte();
			var pop1 = PopCountBytes512(matched1.AsByte(), nibbleLut, lowNibble).AsSByte();
			var pop2 = PopCountBytes512(matched2.AsByte(), nibbleLut, lowNibble).AsSByte();
			var thresh = Vector512.Create((sbyte)(minLcs - 1));
			if (Vector512.GreaterThan(Vector512.Max(Vector512.Max(pop0, pop1), pop2), thresh).ExtractMostSignificantBits() == 0)
				return false;
			return ScoreThreeHits512Byte(pop0, pop1, pop2, thresh, col0, col1, col2, g0Min, g0Max, g1Min, g1Max, g2Min, g2Max,
				l1, sortedBase, ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		if (typeof(T) == typeof(ushort))
		{
			var pop0 = PopCount16_512(PopCountBytes512(matched0.AsByte(), nibbleLut, lowNibble));
			var pop1 = PopCount16_512(PopCountBytes512(matched1.AsByte(), nibbleLut, lowNibble));
			var pop2 = PopCount16_512(PopCountBytes512(matched2.AsByte(), nibbleLut, lowNibble));
			var thresh = Vector512.Create((short)(minLcs - 1));
			if (Vector512.GreaterThan(Vector512.Max(Vector512.Max(pop0, pop1), pop2), thresh).ExtractMostSignificantBits() == 0)
				return false;
			return ScoreThreeHits512UShort(pop0, pop1, pop2, thresh, col0, col1, col2, g0Min, g0Max, g1Min, g1Max, g2Min, g2Max,
				l1, sortedBase, ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		if (typeof(T) == typeof(uint))
		{
			var pop0 = PopCount32_512(PopCountBytes512(matched0.AsByte(), nibbleLut, lowNibble));
			var pop1 = PopCount32_512(PopCountBytes512(matched1.AsByte(), nibbleLut, lowNibble));
			var pop2 = PopCount32_512(PopCountBytes512(matched2.AsByte(), nibbleLut, lowNibble));
			var thresh = Vector512.Create(minLcs - 1);
			if (Vector512.GreaterThan(Vector512.Max(Vector512.Max(pop0, pop1), pop2), thresh).ExtractMostSignificantBits() == 0)
				return false;
			return ScoreThreeHits512UInt(pop0, pop1, pop2, thresh, col0, col1, col2, g0Min, g0Max, g1Min, g1Max, g2Min, g2Max,
				l1, sortedBase, ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
		{
			var pop0 = Avx512BW.SumAbsoluteDifferences(PopCountBytes512(matched0.AsByte(), nibbleLut, lowNibble), Vector512<byte>.Zero).AsInt64();
			var pop1 = Avx512BW.SumAbsoluteDifferences(PopCountBytes512(matched1.AsByte(), nibbleLut, lowNibble), Vector512<byte>.Zero).AsInt64();
			var pop2 = Avx512BW.SumAbsoluteDifferences(PopCountBytes512(matched2.AsByte(), nibbleLut, lowNibble), Vector512<byte>.Zero).AsInt64();
			var thresh = Vector512.Create((long)(minLcs - 1));
			if (Vector512.GreaterThan(Vector512.Max(Vector512.Max(pop0, pop1), pop2), thresh).ExtractMostSignificantBits() == 0)
				return false;
			return ScoreThreeHits512ULong(pop0, pop1, pop2, thresh, col0, col1, col2, g0Min, g0Max, g1Min, g1Max, g2Min, g2Max,
				l1, sortedBase, ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
		}
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreTwoHits512Byte(
		Vector512<sbyte> pop0, Vector512<sbyte> pop1, Vector512<sbyte> thresh,
		int col0, int col1, int g0Min, int g0Max, int g1Min, int g1Max, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = Vector512.GreaterThan(pop0, thresh).ExtractMostSignificantBits();
		if (m0 != 0 && ScoreHits512Byte(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = Vector512.GreaterThan(pop1, thresh).ExtractMostSignificantBits();
		if (m1 != 0 && ScoreHits512Byte(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreTwoHits512UShort(
		Vector512<short> pop0, Vector512<short> pop1, Vector512<short> thresh,
		int col0, int col1, int g0Min, int g0Max, int g1Min, int g1Max, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = Vector512.GreaterThan(pop0, thresh).ExtractMostSignificantBits();
		if (m0 != 0 && ScoreHits512UShort(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = Vector512.GreaterThan(pop1, thresh).ExtractMostSignificantBits();
		if (m1 != 0 && ScoreHits512UShort(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreTwoHits512UInt(
		Vector512<int> pop0, Vector512<int> pop1, Vector512<int> thresh,
		int col0, int col1, int g0Min, int g0Max, int g1Min, int g1Max, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = Vector512.GreaterThan(pop0, thresh).ExtractMostSignificantBits();
		if (m0 != 0 && ScoreHits512UInt(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = Vector512.GreaterThan(pop1, thresh).ExtractMostSignificantBits();
		if (m1 != 0 && ScoreHits512UInt(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreTwoHits512ULong(
		Vector512<long> pop0, Vector512<long> pop1, Vector512<long> thresh,
		int col0, int col1, int g0Min, int g0Max, int g1Min, int g1Max, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = Vector512.GreaterThan(pop0, thresh).ExtractMostSignificantBits();
		if (m0 != 0 && ScoreHits512ULong(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = Vector512.GreaterThan(pop1, thresh).ExtractMostSignificantBits();
		if (m1 != 0 && ScoreHits512ULong(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreThreeHits512Byte(
		Vector512<sbyte> pop0, Vector512<sbyte> pop1, Vector512<sbyte> pop2, Vector512<sbyte> thresh,
		int col0, int col1, int col2, int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max,
		int l1, int sortedBase, ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = Vector512.GreaterThan(pop0, thresh).ExtractMostSignificantBits();
		if (m0 != 0 && ScoreHits512Byte(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = Vector512.GreaterThan(pop1, thresh).ExtractMostSignificantBits();
		if (m1 != 0 && ScoreHits512Byte(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m2 = Vector512.GreaterThan(pop2, thresh).ExtractMostSignificantBits();
		if (m2 != 0 && ScoreHits512Byte(pop2, m2, col2, g2Min, g2Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreThreeHits512UShort(
		Vector512<short> pop0, Vector512<short> pop1, Vector512<short> pop2, Vector512<short> thresh,
		int col0, int col1, int col2, int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max,
		int l1, int sortedBase, ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = Vector512.GreaterThan(pop0, thresh).ExtractMostSignificantBits();
		if (m0 != 0 && ScoreHits512UShort(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = Vector512.GreaterThan(pop1, thresh).ExtractMostSignificantBits();
		if (m1 != 0 && ScoreHits512UShort(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m2 = Vector512.GreaterThan(pop2, thresh).ExtractMostSignificantBits();
		if (m2 != 0 && ScoreHits512UShort(pop2, m2, col2, g2Min, g2Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreThreeHits512UInt(
		Vector512<int> pop0, Vector512<int> pop1, Vector512<int> pop2, Vector512<int> thresh,
		int col0, int col1, int col2, int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max,
		int l1, int sortedBase, ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = Vector512.GreaterThan(pop0, thresh).ExtractMostSignificantBits();
		if (m0 != 0 && ScoreHits512UInt(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = Vector512.GreaterThan(pop1, thresh).ExtractMostSignificantBits();
		if (m1 != 0 && ScoreHits512UInt(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m2 = Vector512.GreaterThan(pop2, thresh).ExtractMostSignificantBits();
		if (m2 != 0 && ScoreHits512UInt(pop2, m2, col2, g2Min, g2Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreThreeHits512ULong(
		Vector512<long> pop0, Vector512<long> pop1, Vector512<long> pop2, Vector512<long> thresh,
		int col0, int col1, int col2, int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max,
		int l1, int sortedBase, ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = Vector512.GreaterThan(pop0, thresh).ExtractMostSignificantBits();
		if (m0 != 0 && ScoreHits512ULong(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = Vector512.GreaterThan(pop1, thresh).ExtractMostSignificantBits();
		if (m1 != 0 && ScoreHits512ULong(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m2 = Vector512.GreaterThan(pop2, thresh).ExtractMostSignificantBits();
		if (m2 != 0 && ScoreHits512ULong(pop2, m2, col2, g2Min, g2Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static bool ScoreHitLanes<TPop>(
		ref TPop buf0, ulong hitMask, int laneShift, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
		where TPop : unmanaged, IBinaryInteger<TPop>
	{
		if (gMin == gMax)
		{
			var bestLcs = -1;
			var bestLane = -1;
			do
			{
				var lane = BitOperations.TrailingZeroCount(hitMask) >> laneShift;
				hitMask &= hitMask - 1;
				if (Unsafe.Add(ref itemLen0, col0 + lane) == 0) continue;
				var lcs = int.CreateTruncating(Unsafe.Add(ref buf0, lane));
				if (lcs > bestLcs) { bestLcs = lcs; bestLane = lane; }
			} while (hitMask != 0);
			if (bestLane >= 0 && 400 * bestLcs >= threshMul * (l1 + gMin))
			{
				var score = TokenSort.ScoreFromLcs(l1, gMin, bestLcs);
				if (score > localB)
				{
					localB = score;
					localBest = Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + bestLane);
					if (localB == 100) return true;
					threshMul = 2 * localB + 1;
					(minL2, maxL2) = TokenSort.ValidLengthRange(l1, localB);
				}
			}
			return false;
		}
		do
		{
			var lane = BitOperations.TrailingZeroCount(hitMask) >> laneShift;
			hitMask &= hitMask - 1;
			var l2 = Unsafe.Add(ref itemLen0, col0 + lane);
			if (l2 == 0) continue;
			var lcs = int.CreateTruncating(Unsafe.Add(ref buf0, lane));
			if (400 * lcs < threshMul * (l1 + l2)) continue;
			var score = TokenSort.ScoreFromLcs(l1, l2, lcs);
			if (score > localB)
			{
				localB = score;
				localBest = Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + lane);
				if (localB == 100) return true;
				threshMul = 2 * localB + 1;
				(minL2, maxL2) = TokenSort.ValidLengthRange(l1, localB);
			}
		} while (hitMask != 0);
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreHits512Byte(
		Vector512<sbyte> pop, ulong hitMask, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		Span<sbyte> buf = stackalloc sbyte[64];
		ref var buf0 = ref MemoryMarshal.GetReference(buf);
		pop.StoreUnsafe(ref buf0);
		return ScoreHitLanes(ref buf0, hitMask, 0, col0, gMin, gMax, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreHits512UShort(
		Vector512<short> pop, ulong hitMask, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		Span<short> buf = stackalloc short[32];
		ref var buf0 = ref MemoryMarshal.GetReference(buf);
		pop.StoreUnsafe(ref buf0);
		return ScoreHitLanes(ref buf0, hitMask, 0, col0, gMin, gMax, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreHits512UInt(
		Vector512<int> pop, ulong hitMask, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		Span<int> buf = stackalloc int[16];
		ref var buf0 = ref MemoryMarshal.GetReference(buf);
		pop.StoreUnsafe(ref buf0);
		return ScoreHitLanes(ref buf0, hitMask, 0, col0, gMin, gMax, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreHits512ULong(
		Vector512<long> pop, ulong hitMask, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		Span<long> buf = stackalloc long[8];
		ref var buf0 = ref MemoryMarshal.GetReference(buf);
		pop.StoreUnsafe(ref buf0);
		return ScoreHitLanes(ref buf0, hitMask, 0, col0, gMin, gMax, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	// =========================================================================
	// Vector256 (AVX2) short-item paths: 32 byte / 16 ushort / 8 uint / 4 ulong lanes
	// =========================================================================

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static Vector256<byte> PopCountBytes256(Vector256<byte> bytes, Vector256<byte> nibbleLut, Vector256<byte> lowNibble)
	{
		var lo = Avx2.Shuffle(nibbleLut, bytes & lowNibble);
		var hi = Avx2.Shuffle(nibbleLut, Vector256.ShiftRightLogical(bytes.AsUInt16(), 4).AsByte() & lowNibble);
		return lo + hi;
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static Vector256<short> PopCount16_256(Vector256<byte> popBytes) =>
		Avx2.MultiplyAddAdjacent(popBytes, Vector256.Create((sbyte)1));

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static Vector256<int> PopCount32_256(Vector256<byte> popBytes) =>
		Avx2.MultiplyAddAdjacent(
			Avx2.MultiplyAddAdjacent(popBytes, Vector256.Create((sbyte)1)),
			Vector256.Create((short)1));

	bool ScanVector256<T>(Bucket<T> bkt, Worker worker, int l1, ref int bRef, ref int bestIdxRef, ref int minL2Ref, ref int maxL2Ref)
		where T : unmanaged, IBinaryInteger<T>
	{
		var lanes = Vector256<T>.Count;
		var segments = bkt.Segments;
		var segCount = segments.Length;
		if (segCount == 0) return false;

		var localB = bRef;
		var localBest = bestIdxRef;
		var minL2 = minL2Ref;
		var maxL2 = maxL2Ref;
		var threshMul = 2 * localB + 1;

		ref var lenMask0 = ref MemoryMarshal.GetArrayDataReference(bkt.LenMaskCol);
		ref var itemLen0 = ref MemoryMarshal.GetArrayDataReference(bkt.ItemLenCol);
		ref var grpMin0 = ref MemoryMarshal.GetArrayDataReference(bkt.GroupMinLen);
		ref var grpMax0 = ref MemoryMarshal.GetArrayDataReference(bkt.GroupMaxLen);
		ref var sortedToOrig0 = ref MemoryMarshal.GetArrayDataReference(_sortedToOriginal);
		var sortedBase = bkt.SortedBase;

		var nibbleLut = Vector256.Create(
			(byte)0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
			0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
		var lowNibble = Vector256.Create((byte)0x0F);

		var midSeg = 0;
		while (midSeg < segCount && segments[midSeg].MaxLen < l1) midSeg++;
		if (midSeg == segCount) midSeg = segCount - 1;

		for (var dir = 0; dir < 2; dir++)
		{
			var segIdx = dir == 0 ? midSeg : midSeg - 1;
			var segStep = dir == 0 ? 1 : -1;
			for (; (uint)segIdx < (uint)segCount; segIdx += segStep)
			{
				var seg = segments[segIdx];
				if (dir == 0)
				{
					if (seg.MinLen > maxL2) break;
					if (seg.MaxLen < minL2) continue;
				}
				else
				{
					if (seg.MaxLen < minL2) break;
					if (seg.MinLen > maxL2) continue;
				}

				var active = worker.Premultiply(seg.LocalOffset, l1, out var offsets);
				if (active == 0 && localB >= 0) continue;
				if (active < l1 && localB >= 0)
				{
					var l2a = active < seg.MinLen ? seg.MinLen : active > seg.MaxLen ? seg.MaxLen : active;
					if (TokenSort.ScoreFromLcs(l1, l2a, active < l2a ? active : l2a) <= localB) continue;
				}

				ref var peq0 = ref MemoryMarshal.GetArrayDataReference(seg.PeqT);
				ref var off0 = ref MemoryMarshal.GetArrayDataReference(offsets);
				var gStart = seg.Col0 / lanes;
				var gEnd = (seg.Col0 + seg.Width) / lanes;

				var gLo = gStart;
				while (gLo < gEnd && Unsafe.Add(ref grpMax0, gLo) < minL2) gLo++;
				var gHi = gEnd;
				while (gHi > gLo && Unsafe.Add(ref grpMin0, gHi - 1) > maxL2) gHi--;
				if (gLo >= gHi) continue;

				var gMid = gLo;
				while (gMid < gHi && Unsafe.Add(ref grpMax0, gMid) < l1) gMid++;

				for (var g = gMid; g < gHi;)
				{
					var gMin = Unsafe.Add(ref grpMin0, g);
					if (gMin > maxL2) break;
					var gMax = Unsafe.Add(ref grpMax0, g);
					if (gMax < minL2) { g++; continue; }

					var col0 = g * lanes;
					var local = col0 - seg.Col0;
					if (g + 2 < gHi && Unsafe.Add(ref grpMin0, g + 2) <= maxL2)
					{
						var col1 = col0 + lanes;
						var col2 = col1 + lanes;
						var init0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var init1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
						var init2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col2));
						var s0 = init0;
						var s1 = init1;
						var s2 = init2;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
						ref var peqCol2 = ref Unsafe.Add(ref peqCol1, lanes);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var off = offCur;
							offCur = ref Unsafe.Add(ref offCur, 1);
							var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
							var m1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
							var m2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol2, off));
							var u0 = s0 & m0;
							var u1 = s1 & m1;
							var u2 = s2 & m2;
							s0 = (s0 + u0) | (s0 - u0);
							s1 = (s1 + u1) | (s1 - u1);
							s2 = (s2 + u2) | (s2 - u2);
						}

						var matched0 = Vector256.AndNot(init0, s0);
						var matched1 = Vector256.AndNot(init1, s1);
						var matched2 = Vector256.AndNot(init2, s2);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
						if (EvalThreeGroups256(matched0, matched1, matched2, col0, col1, col2,
							gMin, gMax, Unsafe.Add(ref grpMin0, g + 1), Unsafe.Add(ref grpMax0, g + 1),
							Unsafe.Add(ref grpMin0, g + 2), Unsafe.Add(ref grpMax0, g + 2),
							minLcs, l1, sortedBase, ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g += 3;
					}
					else if (g + 1 < gHi && Unsafe.Add(ref grpMin0, g + 1) <= maxL2)
					{
						var col1 = col0 + lanes;
						var init0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var init1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
						var s0 = init0;
						var s1 = init1;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var off = offCur;
							offCur = ref Unsafe.Add(ref offCur, 1);
							var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
							var m1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
							var u0 = s0 & m0;
							var u1 = s1 & m1;
							s0 = (s0 + u0) | (s0 - u0);
							s1 = (s1 + u1) | (s1 - u1);
						}

						var matched0 = Vector256.AndNot(init0, s0);
						var matched1 = Vector256.AndNot(init1, s1);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
						if (EvalTwoGroups256(matched0, matched1, col0, col1,
							gMin, gMax, Unsafe.Add(ref grpMin0, g + 1), Unsafe.Add(ref grpMax0, g + 1),
							minLcs, l1, sortedBase, ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g += 2;
					}
					else
					{
						var init0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var s0 = init0;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol0, offCur));
							offCur = ref Unsafe.Add(ref offCur, 1);
							var u0 = s0 & m0;
							s0 = (s0 + u0) | (s0 - u0);
						}

						var matched0 = Vector256.AndNot(init0, s0);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
						if (EvalOneGroup256(matched0, col0, gMin, gMax, minLcs, l1, sortedBase,
							ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g++;
					}
				}

				for (var g = gMid - 1; g >= gLo;)
				{
					var gMax = Unsafe.Add(ref grpMax0, g);
					if (gMax < minL2) break;
					var gMin = Unsafe.Add(ref grpMin0, g);
					if (gMin > maxL2) { g--; continue; }

					if (g - 2 >= gLo && Unsafe.Add(ref grpMax0, g - 2) >= minL2)
					{
						var g0 = g - 2;
						var col0 = g0 * lanes;
						var col1 = col0 + lanes;
						var col2 = col1 + lanes;
						var local = col0 - seg.Col0;
						var g0Min = Unsafe.Add(ref grpMin0, g0);

						var init0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var init1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
						var init2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col2));
						var s0 = init0;
						var s1 = init1;
						var s2 = init2;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
						ref var peqCol2 = ref Unsafe.Add(ref peqCol1, lanes);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var off = offCur;
							offCur = ref Unsafe.Add(ref offCur, 1);
							var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
							var m1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
							var m2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol2, off));
							var u0 = s0 & m0;
							var u1 = s1 & m1;
							var u2 = s2 & m2;
							s0 = (s0 + u0) | (s0 - u0);
							s1 = (s1 + u1) | (s1 - u1);
							s2 = (s2 + u2) | (s2 - u2);
						}

						var matched0 = Vector256.AndNot(init0, s0);
						var matched1 = Vector256.AndNot(init1, s1);
						var matched2 = Vector256.AndNot(init2, s2);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + g0Min) + 399) / 400;
						if (EvalThreeGroups256(matched0, matched1, matched2, col0, col1, col2,
							g0Min, Unsafe.Add(ref grpMax0, g0),
							Unsafe.Add(ref grpMin0, g0 + 1), Unsafe.Add(ref grpMax0, g0 + 1),
							gMin, gMax, minLcs, l1, sortedBase, ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g -= 3;
					}
					else if (g - 1 >= gLo && Unsafe.Add(ref grpMax0, g - 1) >= minL2)
					{
						var g0 = g - 1;
						var col0 = g0 * lanes;
						var col1 = col0 + lanes;
						var local = col0 - seg.Col0;
						var g0Min = Unsafe.Add(ref grpMin0, g0);
						var g0Max = Unsafe.Add(ref grpMax0, g0);

						var init0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var init1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
						var s0 = init0;
						var s1 = init1;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var off = offCur;
							offCur = ref Unsafe.Add(ref offCur, 1);
							var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
							var m1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
							var u0 = s0 & m0;
							var u1 = s1 & m1;
							s0 = (s0 + u0) | (s0 - u0);
							s1 = (s1 + u1) | (s1 - u1);
						}

						var matched0 = Vector256.AndNot(init0, s0);
						var matched1 = Vector256.AndNot(init1, s1);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + g0Min) + 399) / 400;
						if (EvalTwoGroups256(matched0, matched1, col0, col1, g0Min, g0Max, gMin, gMax, minLcs, l1, sortedBase,
							ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g -= 2;
					}
					else
					{
						var col0 = g * lanes;
						var local = col0 - seg.Col0;
						var init0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
						var s0 = init0;
						ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
						ref var offCur = ref off0;
						ref var offEnd = ref Unsafe.Add(ref off0, active);
						while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
						{
							var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol0, offCur));
							offCur = ref Unsafe.Add(ref offCur, 1);
							var u0 = s0 & m0;
							s0 = (s0 + u0) | (s0 - u0);
						}

						var matched0 = Vector256.AndNot(init0, s0);
						var minLcs = localB < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
						if (EvalOneGroup256(matched0, col0, gMin, gMax, minLcs, l1, sortedBase,
							ref itemLen0, ref sortedToOrig0, nibbleLut, lowNibble,
							ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
						{
							bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
							return true;
						}
						g--;
					}
				}
			}
		}

		bRef = localB; bestIdxRef = localBest; minL2Ref = minL2; maxL2Ref = maxL2;
		return false;
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static bool EvalOneGroup256<T>(
		Vector256<T> matched, int col0, int gMin, int gMax, int minLcs, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		Vector256<byte> nibbleLut, Vector256<byte> lowNibble,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (Avx2.IsSupported)
		{
			if (typeof(T) == typeof(byte))
			{
				var pop8 = PopCountBytes256(matched.AsByte(), nibbleLut, lowNibble).AsSByte();
				var hitMask = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop8, Vector256.Create((sbyte)(minLcs - 1))).AsByte());
				if (hitMask == 0) return false;
				return ScoreHits256Byte(pop8, hitMask, col0, gMin, gMax, l1, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			if (typeof(T) == typeof(ushort))
			{
				var pop16 = PopCount16_256(PopCountBytes256(matched.AsByte(), nibbleLut, lowNibble));
				var hitMask = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop16, Vector256.Create((short)(minLcs - 1))).AsByte());
				if (hitMask == 0) return false;
				return ScoreHits256UShort(pop16, hitMask & 0x5555_5555u, col0, gMin, gMax, l1, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			if (typeof(T) == typeof(uint))
			{
				var pop32 = PopCount32_256(PopCountBytes256(matched.AsByte(), nibbleLut, lowNibble));
				var hitMask = (uint)Avx.MoveMask(Vector256.GreaterThan(pop32, Vector256.Create(minLcs - 1)).AsSingle());
				if (hitMask == 0) return false;
				return ScoreHits256UInt(pop32, hitMask, col0, gMin, gMax, l1, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			{
				var pop64 = Avx2.SumAbsoluteDifferences(PopCountBytes256(matched.AsByte(), nibbleLut, lowNibble), Vector256<byte>.Zero).AsInt64();
				var hitMask = (uint)Avx.MoveMask(Vector256.GreaterThan(pop64, Vector256.Create((long)(minLcs - 1))).AsDouble());
				if (hitMask == 0) return false;
				return ScoreHits256ULong(pop64, hitMask, col0, gMin, gMax, l1, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
		}

		return EvalOneGroupScalarPop(matched, col0, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static bool EvalTwoGroups256<T>(
		Vector256<T> matched0, Vector256<T> matched1, int col0, int col1,
		int g0Min, int g0Max, int g1Min, int g1Max, int minLcs, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		Vector256<byte> nibbleLut, Vector256<byte> lowNibble,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (Avx2.IsSupported)
		{
			if (typeof(T) == typeof(byte))
			{
				var pop0 = PopCountBytes256(matched0.AsByte(), nibbleLut, lowNibble).AsSByte();
				var pop1 = PopCountBytes256(matched1.AsByte(), nibbleLut, lowNibble).AsSByte();
				var thresh = Vector256.Create((sbyte)(minLcs - 1));
				if (Avx2.MoveMask(Vector256.GreaterThan(Vector256.Max(pop0, pop1), thresh).AsByte()) == 0)
					return false;
				return ScoreTwoHits256Byte(pop0, pop1, thresh, col0, col1, g0Min, g0Max, g1Min, g1Max, l1, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			if (typeof(T) == typeof(ushort))
			{
				var pop0 = PopCount16_256(PopCountBytes256(matched0.AsByte(), nibbleLut, lowNibble));
				var pop1 = PopCount16_256(PopCountBytes256(matched1.AsByte(), nibbleLut, lowNibble));
				var thresh = Vector256.Create((short)(minLcs - 1));
				if (Avx2.MoveMask(Vector256.GreaterThan(Vector256.Max(pop0, pop1), thresh).AsByte()) == 0)
					return false;
				return ScoreTwoHits256UShort(pop0, pop1, thresh, col0, col1, g0Min, g0Max, g1Min, g1Max, l1, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			if (typeof(T) == typeof(uint))
			{
				var pop0 = PopCount32_256(PopCountBytes256(matched0.AsByte(), nibbleLut, lowNibble));
				var pop1 = PopCount32_256(PopCountBytes256(matched1.AsByte(), nibbleLut, lowNibble));
				var thresh = Vector256.Create(minLcs - 1);
				if (Avx.MoveMask(Vector256.GreaterThan(Vector256.Max(pop0, pop1), thresh).AsSingle()) == 0)
					return false;
				return ScoreTwoHits256UInt(pop0, pop1, thresh, col0, col1, g0Min, g0Max, g1Min, g1Max, l1, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			{
				var pop0 = Avx2.SumAbsoluteDifferences(PopCountBytes256(matched0.AsByte(), nibbleLut, lowNibble), Vector256<byte>.Zero).AsInt64();
				var pop1 = Avx2.SumAbsoluteDifferences(PopCountBytes256(matched1.AsByte(), nibbleLut, lowNibble), Vector256<byte>.Zero).AsInt64();
				var thresh = Vector256.Create((long)(minLcs - 1));
				var m0 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop0, thresh).AsDouble());
				var m1 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop1, thresh).AsDouble());
				if ((m0 | m1) == 0) return false;
				return ScoreTwoHits256ULong(pop0, pop1, m0, m1, col0, col1, g0Min, g0Max, g1Min, g1Max, l1, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
		}

		return EvalOneGroupScalarPop(matched0, col0, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2)
			|| EvalOneGroupScalarPop(matched1, col1, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static bool EvalThreeGroups256<T>(
		Vector256<T> matched0, Vector256<T> matched1, Vector256<T> matched2,
		int col0, int col1, int col2,
		int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max, int minLcs, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		Vector256<byte> nibbleLut, Vector256<byte> lowNibble,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (Avx2.IsSupported)
		{
			if (typeof(T) == typeof(byte))
			{
				var pop0 = PopCountBytes256(matched0.AsByte(), nibbleLut, lowNibble).AsSByte();
				var pop1 = PopCountBytes256(matched1.AsByte(), nibbleLut, lowNibble).AsSByte();
				var pop2 = PopCountBytes256(matched2.AsByte(), nibbleLut, lowNibble).AsSByte();
				var thresh = Vector256.Create((sbyte)(minLcs - 1));
				if (Avx2.MoveMask(Vector256.GreaterThan(Vector256.Max(Vector256.Max(pop0, pop1), pop2), thresh).AsByte()) == 0)
					return false;
				return ScoreThreeHits256Byte(pop0, pop1, pop2, thresh, col0, col1, col2, g0Min, g0Max, g1Min, g1Max, g2Min, g2Max,
					l1, sortedBase, ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			if (typeof(T) == typeof(ushort))
			{
				var pop0 = PopCount16_256(PopCountBytes256(matched0.AsByte(), nibbleLut, lowNibble));
				var pop1 = PopCount16_256(PopCountBytes256(matched1.AsByte(), nibbleLut, lowNibble));
				var pop2 = PopCount16_256(PopCountBytes256(matched2.AsByte(), nibbleLut, lowNibble));
				var thresh = Vector256.Create((short)(minLcs - 1));
				if (Avx2.MoveMask(Vector256.GreaterThan(Vector256.Max(Vector256.Max(pop0, pop1), pop2), thresh).AsByte()) == 0)
					return false;
				return ScoreThreeHits256UShort(pop0, pop1, pop2, thresh, col0, col1, col2, g0Min, g0Max, g1Min, g1Max, g2Min, g2Max,
					l1, sortedBase, ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			if (typeof(T) == typeof(uint))
			{
				var pop0 = PopCount32_256(PopCountBytes256(matched0.AsByte(), nibbleLut, lowNibble));
				var pop1 = PopCount32_256(PopCountBytes256(matched1.AsByte(), nibbleLut, lowNibble));
				var pop2 = PopCount32_256(PopCountBytes256(matched2.AsByte(), nibbleLut, lowNibble));
				var thresh = Vector256.Create(minLcs - 1);
				if (Avx.MoveMask(Vector256.GreaterThan(Vector256.Max(Vector256.Max(pop0, pop1), pop2), thresh).AsSingle()) == 0)
					return false;
				return ScoreThreeHits256UInt(pop0, pop1, pop2, thresh, col0, col1, col2, g0Min, g0Max, g1Min, g1Max, g2Min, g2Max,
					l1, sortedBase, ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
			{
				var pop0 = Avx2.SumAbsoluteDifferences(PopCountBytes256(matched0.AsByte(), nibbleLut, lowNibble), Vector256<byte>.Zero).AsInt64();
				var pop1 = Avx2.SumAbsoluteDifferences(PopCountBytes256(matched1.AsByte(), nibbleLut, lowNibble), Vector256<byte>.Zero).AsInt64();
				var pop2 = Avx2.SumAbsoluteDifferences(PopCountBytes256(matched2.AsByte(), nibbleLut, lowNibble), Vector256<byte>.Zero).AsInt64();
				var thresh = Vector256.Create((long)(minLcs - 1));
				var m0 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop0, thresh).AsDouble());
				var m1 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop1, thresh).AsDouble());
				var m2 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop2, thresh).AsDouble());
				if ((m0 | m1 | m2) == 0) return false;
				return ScoreThreeHits256ULong(pop0, pop1, pop2, m0, m1, m2, col0, col1, col2, g0Min, g0Max, g1Min, g1Max, g2Min, g2Max,
					l1, sortedBase, ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
			}
		}

		return EvalOneGroupScalarPop(matched0, col0, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2)
			|| EvalOneGroupScalarPop(matched1, col1, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2)
			|| EvalOneGroupScalarPop(matched2, col2, l1, sortedBase,
				ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreTwoHits256Byte(
		Vector256<sbyte> pop0, Vector256<sbyte> pop1, Vector256<sbyte> thresh,
		int col0, int col1, int g0Min, int g0Max, int g1Min, int g1Max, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop0, thresh).AsByte());
		if (m0 != 0 && ScoreHits256Byte(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop1, thresh).AsByte());
		if (m1 != 0 && ScoreHits256Byte(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreTwoHits256UShort(
		Vector256<short> pop0, Vector256<short> pop1, Vector256<short> thresh,
		int col0, int col1, int g0Min, int g0Max, int g1Min, int g1Max, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop0, thresh).AsByte()) & 0x5555_5555u;
		if (m0 != 0 && ScoreHits256UShort(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop1, thresh).AsByte()) & 0x5555_5555u;
		if (m1 != 0 && ScoreHits256UShort(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreTwoHits256UInt(
		Vector256<int> pop0, Vector256<int> pop1, Vector256<int> thresh,
		int col0, int col1, int g0Min, int g0Max, int g1Min, int g1Max, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop0, thresh).AsSingle());
		if (m0 != 0 && ScoreHits256UInt(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop1, thresh).AsSingle());
		if (m1 != 0 && ScoreHits256UInt(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreTwoHits256ULong(
		Vector256<long> pop0, Vector256<long> pop1, uint m0, uint m1,
		int col0, int col1, int g0Min, int g0Max, int g1Min, int g1Max, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		if (m0 != 0 && ScoreHits256ULong(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		if (m1 != 0 && ScoreHits256ULong(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreThreeHits256Byte(
		Vector256<sbyte> pop0, Vector256<sbyte> pop1, Vector256<sbyte> pop2, Vector256<sbyte> thresh,
		int col0, int col1, int col2, int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max,
		int l1, int sortedBase, ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop0, thresh).AsByte());
		if (m0 != 0 && ScoreHits256Byte(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop1, thresh).AsByte());
		if (m1 != 0 && ScoreHits256Byte(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m2 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop2, thresh).AsByte());
		if (m2 != 0 && ScoreHits256Byte(pop2, m2, col2, g2Min, g2Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreThreeHits256UShort(
		Vector256<short> pop0, Vector256<short> pop1, Vector256<short> pop2, Vector256<short> thresh,
		int col0, int col1, int col2, int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max,
		int l1, int sortedBase, ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop0, thresh).AsByte()) & 0x5555_5555u;
		if (m0 != 0 && ScoreHits256UShort(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop1, thresh).AsByte()) & 0x5555_5555u;
		if (m1 != 0 && ScoreHits256UShort(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m2 = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop2, thresh).AsByte()) & 0x5555_5555u;
		if (m2 != 0 && ScoreHits256UShort(pop2, m2, col2, g2Min, g2Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreThreeHits256UInt(
		Vector256<int> pop0, Vector256<int> pop1, Vector256<int> pop2, Vector256<int> thresh,
		int col0, int col1, int col2, int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max,
		int l1, int sortedBase, ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		var m0 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop0, thresh).AsSingle());
		if (m0 != 0 && ScoreHits256UInt(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m1 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop1, thresh).AsSingle());
		if (m1 != 0 && ScoreHits256UInt(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		var m2 = (uint)Avx.MoveMask(Vector256.GreaterThan(pop2, thresh).AsSingle());
		if (m2 != 0 && ScoreHits256UInt(pop2, m2, col2, g2Min, g2Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreThreeHits256ULong(
		Vector256<long> pop0, Vector256<long> pop1, Vector256<long> pop2, uint m0, uint m1, uint m2,
		int col0, int col1, int col2, int g0Min, int g0Max, int g1Min, int g1Max, int g2Min, int g2Max,
		int l1, int sortedBase, ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		if (m0 != 0 && ScoreHits256ULong(pop0, m0, col0, g0Min, g0Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		if (m1 != 0 && ScoreHits256ULong(pop1, m1, col1, g1Min, g1Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		if (m2 != 0 && ScoreHits256ULong(pop2, m2, col2, g2Min, g2Max, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2))
			return true;
		return false;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreHits256Byte(
		Vector256<sbyte> pop, uint hitMask, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		Span<sbyte> buf = stackalloc sbyte[32];
		ref var buf0 = ref MemoryMarshal.GetReference(buf);
		pop.StoreUnsafe(ref buf0);
		return ScoreHitLanes(ref buf0, hitMask, 0, col0, gMin, gMax, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreHits256UShort(
		Vector256<short> pop, uint hitMask, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		Span<short> buf = stackalloc short[16];
		ref var buf0 = ref MemoryMarshal.GetReference(buf);
		pop.StoreUnsafe(ref buf0);
		return ScoreHitLanes(ref buf0, hitMask, 1, col0, gMin, gMax, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreHits256UInt(
		Vector256<int> pop, uint hitMask, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		Span<int> buf = stackalloc int[8];
		ref var buf0 = ref MemoryMarshal.GetReference(buf);
		pop.StoreUnsafe(ref buf0);
		return ScoreHitLanes(ref buf0, hitMask, 0, col0, gMin, gMax, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static bool ScoreHits256ULong(
		Vector256<long> pop, uint hitMask, int col0, int gMin, int gMax, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
	{
		Span<long> buf = stackalloc long[4];
		ref var buf0 = ref MemoryMarshal.GetReference(buf);
		pop.StoreUnsafe(ref buf0);
		return ScoreHitLanes(ref buf0, hitMask, 0, col0, gMin, gMax, l1, sortedBase,
			ref itemLen0, ref sortedToOrig0, ref localB, ref localBest, ref threshMul, ref minL2, ref maxL2);
	}

	static bool EvalOneGroupScalarPop<T>(
		Vector256<T> matched, int col0, int l1, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0,
		ref int localB, ref int localBest, ref int threshMul, ref int minL2, ref int maxL2)
		where T : unmanaged, IBinaryInteger<T>
	{
		var lanes = Vector256<T>.Count;
		Span<T> buf = stackalloc T[lanes];
		matched.StoreUnsafe(ref MemoryMarshal.GetReference(buf));
		for (var lane = 0; lane < lanes; lane++)
		{
			var l2 = Unsafe.Add(ref itemLen0, col0 + lane);
			if (l2 == 0) continue;
			var lcs = BitOperations.PopCount(ulong.CreateTruncating(buf[lane]));
			if (400 * lcs < threshMul * (l1 + l2)) continue;
			var score = TokenSort.ScoreFromLcs(l1, l2, lcs);
			if (score > localB)
			{
				localB = score;
				localBest = Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + lane);
				if (localB == 100) return true;
				threshMul = 2 * localB + 1;
				(minL2, maxL2) = TokenSort.ValidLengthRange(l1, localB);
			}
		}
		return false;
	}

	/// <summary>Scalar fallback over the 64-bit bucket (all short items when SIMD is off).</summary>
	bool ScanScalar(Bucket<ulong> bkt, Worker worker, int l1, ref int b, ref int bestIdx, ref int minL2, ref int maxL2)
	{
		var lanes = Vector256<ulong>.Count;
		var threshMul = 2 * b + 1;
		foreach (var seg in bkt.Segments)
		{
			if (seg.MaxLen < minL2) continue;
			if (seg.MinLen > maxL2) break;
			var active = worker.Premultiply(seg.LocalOffset, l1, out var offsets);
			if (active == 0 && b >= 0) continue;
			if (active < l1 && b >= 0)
			{
				var l2a = active < seg.MinLen ? seg.MinLen : active > seg.MaxLen ? seg.MaxLen : active;
				if (TokenSort.ScoreFromLcs(l1, l2a, active < l2a ? active : l2a) <= b) continue;
			}
			var peq = seg.PeqT;
			var end = seg.Col0 + seg.Width;
			for (int g = seg.Col0 / lanes, col0 = seg.Col0, local = 0; col0 < end; g++, col0 += lanes, local += lanes)
			{
				if (bkt.GroupMaxLen[g] < minL2) continue;
				if (bkt.GroupMinLen[g] > maxL2) break;

				for (var lane = 0; lane < lanes; lane++)
				{
					var l2 = bkt.ItemLenCol[col0 + lane];
					if (l2 < minL2 || l2 > maxL2) continue;
					var init = bkt.LenMaskCol[col0 + lane];
					var s = init;
					for (var j = 0; j < active; j++)
					{
						var u = s & peq[offsets[j] + local + lane];
						unchecked { s = (s + u) | (s - u); }
					}
					var lcs = BitOperations.PopCount(~s & init);
					if (400 * lcs < threshMul * (l1 + l2)) continue;
					var score = TokenSort.ScoreFromLcs(l1, l2, lcs);
					if (score > b)
					{
						b = score;
						bestIdx = _sortedToOriginal[bkt.SortedBase + col0 + lane];
						if (b == 100) return true;
						threshMul = 2 * b + 1;
						(minL2, maxL2) = TokenSort.ValidLengthRange(l1, b);
					}
				}
			}
		}
		return false;
	}

	// =========================================================================
	// Multi-block long-item paths (> 64 chars): Vector512 (8 lanes), Vector256 (4 lanes), Scalar
	// =========================================================================

	int LcsLong(LongItem item, Worker worker, int l1, int b)
	{
		var blocks = item.Blocks;
		var s = worker.Blocks(_maxBlocks).AsSpan(0, blocks);
		s.Fill(ulong.MaxValue);
		s[blocks - 1] = item.LastMask;
		ref var s0 = ref MemoryMarshal.GetReference(s);
		ref var peq0 = ref MemoryMarshal.GetArrayDataReference(item.Peq);
		ref var lo0 = ref MemoryMarshal.GetArrayDataReference(item.LocalOffset);
		ref var codes0 = ref MemoryMarshal.GetArrayDataReference(worker.Codes);

		if (b >= 0)
		{
			var minLcs = (int)(((long)(2 * b + 1) * (l1 + item.Length)) / 400);
			var bandLeft = Math.Max(0, item.Length - minLcs);
			var bandRight = Math.Max(0, l1 - minLcs);
			if (((bandLeft + bandRight) >> 6) + 2 < blocks)
			{
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					var fb = j > bandRight ? (j - bandRight) >> 6 : 0;
					if (fb >= blocks) break;
					var lb = Math.Min(blocks, ((j + bandLeft) >> 6) + 1);
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					ulong carry = 0;
					for (var k = fb; k < lb; k++)
					{
						var sk = Unsafe.Add(ref s0, k);
						var u = sk & Unsafe.Add(ref row0, k);
						unchecked
						{
							var sum = sk + u + carry;
							carry = (u | (sk & ~sum)) >>> 63;
							Unsafe.Add(ref s0, k) = sum | (sk - u);
						}
					}
				}
				return TokenSort.CountZeroBits(s, item.LastMask);
			}
		}

		for (var j = 0; j < l1; j++)
		{
			var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
			if (rowOff == 0) continue;
			ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
			ulong carry = 0;
			for (var k = 0; k < blocks; k++)
			{
				var sk = Unsafe.Add(ref s0, k);
				var u = sk & Unsafe.Add(ref row0, k);
				unchecked
				{
					var sum = sk + u + carry;
					carry = (u | (sk & ~sum)) >>> 63;
					Unsafe.Add(ref s0, k) = sum | (sk - u);
				}
			}
		}
		return TokenSort.CountZeroBits(s, item.LastMask);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void LongStepFirst512(ref Vector512<ulong> s, Vector512<ulong> m, out Vector512<ulong> carry)
	{
		var sk = s;
		var u = sk & m;
		var sum = sk + u;
		carry = Avx512F.TernaryLogic(u, sk, sum, 0xF4) >>> 63;
		s = Avx512F.TernaryLogic(sum, sk, u, 0xF4);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void LongStepMid512(ref Vector512<ulong> s, Vector512<ulong> m, ref Vector512<ulong> carry)
	{
		var sk = s;
		var u = sk & m;
		var sum = sk + u + carry;
		carry = Avx512F.TernaryLogic(u, sk, sum, 0xF4) >>> 63;
		s = Avx512F.TernaryLogic(sum, sk, u, 0xF4);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void LongStepLast512(ref Vector512<ulong> s, Vector512<ulong> m, Vector512<ulong> carry)
	{
		var sk = s;
		var u = sk & m;
		var sum = sk + u + carry;
		s = Avx512F.TernaryLogic(sum, sk, u, 0xF4);
	}

	static void RunLongGroup512(LongGroup grp, Worker worker, int l1, Span<ulong> state)
	{
		const int L = 8;
		var blocks = grp.Blocks;
		ref var state0 = ref MemoryMarshal.GetReference(state);
		ref var init0 = ref MemoryMarshal.GetArrayDataReference(grp.InitState);
		ref var peq0 = ref MemoryMarshal.GetArrayDataReference(grp.PeqT);
		ref var lo0 = ref MemoryMarshal.GetArrayDataReference(grp.LocalOffset);
		ref var codes0 = ref MemoryMarshal.GetArrayDataReference(worker.Codes);
		var rowStride = blocks * L;

		switch (blocks)
		{
			case 2:
			{
				var s0 = Vector512.LoadUnsafe(ref init0);
				var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref row), out var c);
					LongStepLast512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				return;
			}
			case 3:
			{
				var s0 = Vector512.LoadUnsafe(ref init0);
				var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref row), out var c);
					LongStepMid512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepLast512(ref s2, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				return;
			}
			case 4:
			{
				var s0 = Vector512.LoadUnsafe(ref init0);
				var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref row), out var c);
					LongStepMid512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid512(ref s2, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepLast512(ref s3, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				return;
			}
			case 5:
			{
				var s0 = Vector512.LoadUnsafe(ref init0);
				var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				var s4 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 4 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref row), out var c);
					LongStepMid512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid512(ref s2, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepMid512(ref s3, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), ref c);
					LongStepLast512(ref s4, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 4 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				s4.StoreUnsafe(ref Unsafe.Add(ref state0, 4 * L));
				return;
			}
			case 6:
			{
				var s0 = Vector512.LoadUnsafe(ref init0);
				var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				var s4 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 4 * L));
				var s5 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 5 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref row), out var c);
					LongStepMid512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid512(ref s2, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepMid512(ref s3, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), ref c);
					LongStepMid512(ref s4, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 4 * L)), ref c);
					LongStepLast512(ref s5, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 5 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				s4.StoreUnsafe(ref Unsafe.Add(ref state0, 4 * L));
				s5.StoreUnsafe(ref Unsafe.Add(ref state0, 5 * L));
				return;
			}
			case 7:
			{
				var s0 = Vector512.LoadUnsafe(ref init0);
				var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				var s4 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 4 * L));
				var s5 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 5 * L));
				var s6 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 6 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref row), out var c);
					LongStepMid512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid512(ref s2, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepMid512(ref s3, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), ref c);
					LongStepMid512(ref s4, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 4 * L)), ref c);
					LongStepMid512(ref s5, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 5 * L)), ref c);
					LongStepLast512(ref s6, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 6 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				s4.StoreUnsafe(ref Unsafe.Add(ref state0, 4 * L));
				s5.StoreUnsafe(ref Unsafe.Add(ref state0, 5 * L));
				s6.StoreUnsafe(ref Unsafe.Add(ref state0, 6 * L));
				return;
			}
			case 8:
			{
				var s0 = Vector512.LoadUnsafe(ref init0);
				var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				var s4 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 4 * L));
				var s5 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 5 * L));
				var s6 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 6 * L));
				var s7 = Vector512.LoadUnsafe(ref Unsafe.Add(ref init0, 7 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref row), out var c);
					LongStepMid512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid512(ref s2, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepMid512(ref s3, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), ref c);
					LongStepMid512(ref s4, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 4 * L)), ref c);
					LongStepMid512(ref s5, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 5 * L)), ref c);
					LongStepMid512(ref s6, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 6 * L)), ref c);
					LongStepLast512(ref s7, Vector512.LoadUnsafe(ref Unsafe.Add(ref row, 7 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				s4.StoreUnsafe(ref Unsafe.Add(ref state0, 4 * L));
				s5.StoreUnsafe(ref Unsafe.Add(ref state0, 5 * L));
				s6.StoreUnsafe(ref Unsafe.Add(ref state0, 6 * L));
				s7.StoreUnsafe(ref Unsafe.Add(ref state0, 7 * L));
				return;
			}
			default:
			{
				grp.InitState.AsSpan().CopyTo(state);
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					var carry = Vector512<ulong>.Zero;
					for (var k = 0; k < rowStride; k += L)
					{
						var sk = Vector512.LoadUnsafe(ref Unsafe.Add(ref state0, k));
						var m = Vector512.LoadUnsafe(ref Unsafe.Add(ref row, k));
						LongStepMid512(ref sk, m, ref carry);
						sk.StoreUnsafe(ref Unsafe.Add(ref state0, k));
					}
				}
				return;
			}
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void LongStepFirst256(ref Vector256<ulong> s, Vector256<ulong> m, out Vector256<ulong> carry)
	{
		var sk = s;
		var u = sk & m;
		var sum = sk + u;
		if (Avx512F.VL.IsSupported)
		{
			carry = Avx512F.VL.TernaryLogic(u, sk, sum, 0xF4) >>> 63;
			s = Avx512F.VL.TernaryLogic(sum, sk, u, 0xF4);
		}
		else
		{
			carry = (u | Vector256.AndNot(sk, sum)) >>> 63;
			s = sum | (sk - u);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void LongStepMid256(ref Vector256<ulong> s, Vector256<ulong> m, ref Vector256<ulong> carry)
	{
		var sk = s;
		var u = sk & m;
		var sum = sk + u + carry;
		if (Avx512F.VL.IsSupported)
		{
			carry = Avx512F.VL.TernaryLogic(u, sk, sum, 0xF4) >>> 63;
			s = Avx512F.VL.TernaryLogic(sum, sk, u, 0xF4);
		}
		else
		{
			carry = (u | Vector256.AndNot(sk, sum)) >>> 63;
			s = sum | (sk - u);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void LongStepLast256(ref Vector256<ulong> s, Vector256<ulong> m, Vector256<ulong> carry)
	{
		var sk = s;
		var u = sk & m;
		var sum = sk + u + carry;
		s = Avx512F.VL.IsSupported
			? Avx512F.VL.TernaryLogic(sum, sk, u, 0xF4)
			: sum | (sk - u);
	}

	static void RunLongGroup256(LongGroup grp, Worker worker, int l1, Span<ulong> state)
	{
		const int L = 4;
		var blocks = grp.Blocks;
		ref var state0 = ref MemoryMarshal.GetReference(state);
		ref var init0 = ref MemoryMarshal.GetArrayDataReference(grp.InitState);
		ref var peq0 = ref MemoryMarshal.GetArrayDataReference(grp.PeqT);
		ref var lo0 = ref MemoryMarshal.GetArrayDataReference(grp.LocalOffset);
		ref var codes0 = ref MemoryMarshal.GetArrayDataReference(worker.Codes);
		var rowStride = blocks * L;

		switch (blocks)
		{
			case 2:
			{
				var s0 = Vector256.LoadUnsafe(ref init0);
				var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref row), out var c);
					LongStepLast256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				return;
			}
			case 3:
			{
				var s0 = Vector256.LoadUnsafe(ref init0);
				var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref row), out var c);
					LongStepMid256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepLast256(ref s2, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				return;
			}
			case 4:
			{
				var s0 = Vector256.LoadUnsafe(ref init0);
				var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref row), out var c);
					LongStepMid256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid256(ref s2, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepLast256(ref s3, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				return;
			}
			case 5:
			{
				var s0 = Vector256.LoadUnsafe(ref init0);
				var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				var s4 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 4 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref row), out var c);
					LongStepMid256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid256(ref s2, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepMid256(ref s3, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), ref c);
					LongStepLast256(ref s4, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 4 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				s4.StoreUnsafe(ref Unsafe.Add(ref state0, 4 * L));
				return;
			}
			case 6:
			{
				var s0 = Vector256.LoadUnsafe(ref init0);
				var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				var s4 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 4 * L));
				var s5 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 5 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref row), out var c);
					LongStepMid256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid256(ref s2, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepMid256(ref s3, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), ref c);
					LongStepMid256(ref s4, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 4 * L)), ref c);
					LongStepLast256(ref s5, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 5 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				s4.StoreUnsafe(ref Unsafe.Add(ref state0, 4 * L));
				s5.StoreUnsafe(ref Unsafe.Add(ref state0, 5 * L));
				return;
			}
			case 7:
			{
				var s0 = Vector256.LoadUnsafe(ref init0);
				var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				var s4 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 4 * L));
				var s5 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 5 * L));
				var s6 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 6 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref row), out var c);
					LongStepMid256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid256(ref s2, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepMid256(ref s3, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), ref c);
					LongStepMid256(ref s4, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 4 * L)), ref c);
					LongStepMid256(ref s5, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 5 * L)), ref c);
					LongStepLast256(ref s6, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 6 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				s4.StoreUnsafe(ref Unsafe.Add(ref state0, 4 * L));
				s5.StoreUnsafe(ref Unsafe.Add(ref state0, 5 * L));
				s6.StoreUnsafe(ref Unsafe.Add(ref state0, 6 * L));
				return;
			}
			case 8:
			{
				var s0 = Vector256.LoadUnsafe(ref init0);
				var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, L));
				var s2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 2 * L));
				var s3 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 3 * L));
				var s4 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 4 * L));
				var s5 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 5 * L));
				var s6 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 6 * L));
				var s7 = Vector256.LoadUnsafe(ref Unsafe.Add(ref init0, 7 * L));
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref row), out var c);
					LongStepMid256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, L)), ref c);
					LongStepMid256(ref s2, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 2 * L)), ref c);
					LongStepMid256(ref s3, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 3 * L)), ref c);
					LongStepMid256(ref s4, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 4 * L)), ref c);
					LongStepMid256(ref s5, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 5 * L)), ref c);
					LongStepMid256(ref s6, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 6 * L)), ref c);
					LongStepLast256(ref s7, Vector256.LoadUnsafe(ref Unsafe.Add(ref row, 7 * L)), c);
				}
				s0.StoreUnsafe(ref state0);
				s1.StoreUnsafe(ref Unsafe.Add(ref state0, L));
				s2.StoreUnsafe(ref Unsafe.Add(ref state0, 2 * L));
				s3.StoreUnsafe(ref Unsafe.Add(ref state0, 3 * L));
				s4.StoreUnsafe(ref Unsafe.Add(ref state0, 4 * L));
				s5.StoreUnsafe(ref Unsafe.Add(ref state0, 5 * L));
				s6.StoreUnsafe(ref Unsafe.Add(ref state0, 6 * L));
				s7.StoreUnsafe(ref Unsafe.Add(ref state0, 7 * L));
				return;
			}
			default:
			{
				grp.InitState.AsSpan().CopyTo(state);
				for (var j = 0; j < l1; j++)
				{
					var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
					if (rowOff == 0) continue;
					ref var row = ref Unsafe.Add(ref peq0, rowOff);
					var carry = Vector256<ulong>.Zero;
					for (var k = 0; k < rowStride; k += L)
					{
						var sk = Vector256.LoadUnsafe(ref Unsafe.Add(ref state0, k));
						var m = Vector256.LoadUnsafe(ref Unsafe.Add(ref row, k));
						LongStepMid256(ref sk, m, ref carry);
						sk.StoreUnsafe(ref Unsafe.Add(ref state0, k));
					}
				}
				return;
			}
		}
	}

	// Ukkonen-banded SIMD multi-block LCS (8 lanes, AVX-512): restricts block updates on each
	// query row to [firstBlock, lastBlock) covering every LCS path that can exceed the current bar.
	// Piecewise-constant row intervals keep active blocks in zmm registers across up to 64 rows.
	static void RunLongGroupBanded512(LongGroup grp, Worker worker, int l1, int bandLeft, int bandRight, Span<ulong> state)
	{
		const int L = 8;
		var blocks = grp.Blocks;
		grp.InitState.AsSpan().CopyTo(state);
		ref var state0 = ref MemoryMarshal.GetReference(state);
		ref var peq0 = ref MemoryMarshal.GetArrayDataReference(grp.PeqT);
		ref var lo0 = ref MemoryMarshal.GetArrayDataReference(grp.LocalOffset);
		ref var codes0 = ref MemoryMarshal.GetArrayDataReference(worker.Codes);

		for (var row = 0; row < l1;)
		{
			var fb = row > bandRight ? (row - bandRight) >> 6 : 0;
			if (fb >= blocks) break;
			var lb = ((row + bandLeft) >> 6) + 1;
			if (lb > blocks) lb = blocks;

			var nextFirst = (int)Math.Min((long)l1, (long)bandRight + ((long)(fb + 1) << 6));
			var nextLast = lb < blocks ? (int)Math.Min((long)l1, ((long)lb << 6) - bandLeft) : l1;
			var rowEnd = nextFirst < nextLast ? nextFirst : nextLast;

			var fbOff = fb * L;
			ref var stBase = ref Unsafe.Add(ref state0, fbOff);
			switch (lb - fb)
			{
				case 1:
				{
					var s0 = Vector512.LoadUnsafe(ref stBase);
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peq0, rowOff + fbOff));
						var u0 = s0 & m0;
						s0 = Avx512F.TernaryLogic(s0 + u0, s0, u0, 0xF4);
					}
					s0.StoreUnsafe(ref stBase);
					break;
				}
				case 2:
				{
					var s0 = Vector512.LoadUnsafe(ref stBase);
					var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref stBase, L));
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						ref var r = ref Unsafe.Add(ref peq0, rowOff + fbOff);
						LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref r), out var c);
						LongStepLast512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref r, L)), c);
					}
					s0.StoreUnsafe(ref stBase);
					s1.StoreUnsafe(ref Unsafe.Add(ref stBase, L));
					break;
				}
				case 3:
				{
					var s0 = Vector512.LoadUnsafe(ref stBase);
					var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref stBase, L));
					var s2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref stBase, 2 * L));
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						ref var r = ref Unsafe.Add(ref peq0, rowOff + fbOff);
						LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref r), out var c);
						LongStepMid512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref r, L)), ref c);
						LongStepLast512(ref s2, Vector512.LoadUnsafe(ref Unsafe.Add(ref r, 2 * L)), c);
					}
					s0.StoreUnsafe(ref stBase);
					s1.StoreUnsafe(ref Unsafe.Add(ref stBase, L));
					s2.StoreUnsafe(ref Unsafe.Add(ref stBase, 2 * L));
					break;
				}
				case 4:
				{
					var s0 = Vector512.LoadUnsafe(ref stBase);
					var s1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref stBase, L));
					var s2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref stBase, 2 * L));
					var s3 = Vector512.LoadUnsafe(ref Unsafe.Add(ref stBase, 3 * L));
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						ref var r = ref Unsafe.Add(ref peq0, rowOff + fbOff);
						LongStepFirst512(ref s0, Vector512.LoadUnsafe(ref r), out var c);
						LongStepMid512(ref s1, Vector512.LoadUnsafe(ref Unsafe.Add(ref r, L)), ref c);
						LongStepMid512(ref s2, Vector512.LoadUnsafe(ref Unsafe.Add(ref r, 2 * L)), ref c);
						LongStepLast512(ref s3, Vector512.LoadUnsafe(ref Unsafe.Add(ref r, 3 * L)), c);
					}
					s0.StoreUnsafe(ref stBase);
					s1.StoreUnsafe(ref Unsafe.Add(ref stBase, L));
					s2.StoreUnsafe(ref Unsafe.Add(ref stBase, 2 * L));
					s3.StoreUnsafe(ref Unsafe.Add(ref stBase, 3 * L));
					break;
				}
				default:
				{
					var spanLen = (lb - fb) * L;
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						ref var r = ref Unsafe.Add(ref peq0, rowOff + fbOff);
						var carry = Vector512<ulong>.Zero;
						for (var k = 0; k < spanLen; k += L)
						{
							var sk = Vector512.LoadUnsafe(ref Unsafe.Add(ref stBase, k));
							var m = Vector512.LoadUnsafe(ref Unsafe.Add(ref r, k));
							LongStepMid512(ref sk, m, ref carry);
							sk.StoreUnsafe(ref Unsafe.Add(ref stBase, k));
						}
					}
					break;
				}
			}
			row = rowEnd;
		}
	}

	static void RunLongGroupBanded256(LongGroup grp, Worker worker, int l1, int bandLeft, int bandRight, Span<ulong> state)
	{
		const int L = 4;
		var blocks = grp.Blocks;
		grp.InitState.AsSpan().CopyTo(state);
		ref var state0 = ref MemoryMarshal.GetReference(state);
		ref var peq0 = ref MemoryMarshal.GetArrayDataReference(grp.PeqT);
		ref var lo0 = ref MemoryMarshal.GetArrayDataReference(grp.LocalOffset);
		ref var codes0 = ref MemoryMarshal.GetArrayDataReference(worker.Codes);

		for (var row = 0; row < l1;)
		{
			var fb = row > bandRight ? (row - bandRight) >> 6 : 0;
			if (fb >= blocks) break;
			var lb = ((row + bandLeft) >> 6) + 1;
			if (lb > blocks) lb = blocks;

			var nextFirst = (int)Math.Min((long)l1, (long)bandRight + ((long)(fb + 1) << 6));
			var nextLast = lb < blocks ? (int)Math.Min((long)l1, ((long)lb << 6) - bandLeft) : l1;
			var rowEnd = nextFirst < nextLast ? nextFirst : nextLast;

			var fbOff = fb * L;
			ref var stBase = ref Unsafe.Add(ref state0, fbOff);
			switch (lb - fb)
			{
				case 1:
				{
					var s0 = Vector256.LoadUnsafe(ref stBase);
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peq0, rowOff + fbOff));
						var u0 = s0 & m0;
						s0 = (s0 + u0) | (s0 - u0);
					}
					s0.StoreUnsafe(ref stBase);
					break;
				}
				case 2:
				{
					var s0 = Vector256.LoadUnsafe(ref stBase);
					var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref stBase, L));
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						ref var r = ref Unsafe.Add(ref peq0, rowOff + fbOff);
						LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref r), out var c);
						LongStepLast256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref r, L)), c);
					}
					s0.StoreUnsafe(ref stBase);
					s1.StoreUnsafe(ref Unsafe.Add(ref stBase, L));
					break;
				}
				case 3:
				{
					var s0 = Vector256.LoadUnsafe(ref stBase);
					var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref stBase, L));
					var s2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref stBase, 2 * L));
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						ref var r = ref Unsafe.Add(ref peq0, rowOff + fbOff);
						LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref r), out var c);
						LongStepMid256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref r, L)), ref c);
						LongStepLast256(ref s2, Vector256.LoadUnsafe(ref Unsafe.Add(ref r, 2 * L)), c);
					}
					s0.StoreUnsafe(ref stBase);
					s1.StoreUnsafe(ref Unsafe.Add(ref stBase, L));
					s2.StoreUnsafe(ref Unsafe.Add(ref stBase, 2 * L));
					break;
				}
				case 4:
				{
					var s0 = Vector256.LoadUnsafe(ref stBase);
					var s1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref stBase, L));
					var s2 = Vector256.LoadUnsafe(ref Unsafe.Add(ref stBase, 2 * L));
					var s3 = Vector256.LoadUnsafe(ref Unsafe.Add(ref stBase, 3 * L));
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						ref var r = ref Unsafe.Add(ref peq0, rowOff + fbOff);
						LongStepFirst256(ref s0, Vector256.LoadUnsafe(ref r), out var c);
						LongStepMid256(ref s1, Vector256.LoadUnsafe(ref Unsafe.Add(ref r, L)), ref c);
						LongStepMid256(ref s2, Vector256.LoadUnsafe(ref Unsafe.Add(ref r, 2 * L)), ref c);
						LongStepLast256(ref s3, Vector256.LoadUnsafe(ref Unsafe.Add(ref r, 3 * L)), c);
					}
					s0.StoreUnsafe(ref stBase);
					s1.StoreUnsafe(ref Unsafe.Add(ref stBase, L));
					s2.StoreUnsafe(ref Unsafe.Add(ref stBase, 2 * L));
					s3.StoreUnsafe(ref Unsafe.Add(ref stBase, 3 * L));
					break;
				}
				default:
				{
					var spanLen = (lb - fb) * L;
					for (var j = row; j < rowEnd; j++)
					{
						var rowOff = Unsafe.Add(ref lo0, Unsafe.Add(ref codes0, j));
						if (rowOff == 0) continue;
						ref var r = ref Unsafe.Add(ref peq0, rowOff + fbOff);
						var carry = Vector256<ulong>.Zero;
						for (var k = 0; k < spanLen; k += L)
						{
							var sk = Vector256.LoadUnsafe(ref Unsafe.Add(ref stBase, k));
							var m = Vector256.LoadUnsafe(ref Unsafe.Add(ref r, k));
							LongStepMid256(ref sk, m, ref carry);
							sk.StoreUnsafe(ref Unsafe.Add(ref stBase, k));
						}
					}
					break;
				}
			}
			row = rowEnd;
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void RunLongGroup(LongGroup grp, Worker worker, int l1, int b, int threshMul, int minL2, int maxL2, Span<ulong> state)
	{
		if (b >= 0)
		{
			var effMin = grp.MinLen > minL2 ? grp.MinLen : minL2;
			var effMax = grp.MaxLen < maxL2 ? grp.MaxLen : maxL2;
			var bandLeft = Math.Max(0, effMax - (int)(((long)threshMul * (l1 + effMax)) / 400));
			var bandRight = Math.Max(0, l1 - (int)(((long)threshMul * (l1 + effMin)) / 400));
			if (((bandLeft + bandRight) >> 6) + 2 < grp.Blocks)
			{
				if (UseVector512)
					RunLongGroupBanded512(grp, worker, l1, bandLeft, bandRight, state);
				else
					RunLongGroupBanded256(grp, worker, l1, bandLeft, bandRight, state);
				return;
			}
		}
		if (UseVector512)
			RunLongGroup512(grp, worker, l1, state);
		else
			RunLongGroup256(grp, worker, l1, state);
	}

	bool ScanLongGroups(Worker worker, int l1, ref int b, ref int bestIdx, ref int minL2, ref int maxL2)
	{
		var groups = _longGroups;
		var count = groups.Length;
		if (groups[count - 1].MaxLen < minL2 || groups[0].MinLen > maxL2) return false;

		var lanes = _longLanes;
		var stateBuf = worker.Blocks(_maxBlocks * lanes);
		var mid = 0;
		while (mid < count && groups[mid].MaxLen < l1) mid++;
		if (mid == count) mid = count - 1;

		var threshMul = 2 * b + 1;
		for (var dir = 0; dir < 2; dir++)
		{
			var g = dir == 0 ? mid : mid - 1;
			var step = dir == 0 ? 1 : -1;
			for (; (uint)g < (uint)count; g += step)
			{
				var grp = groups[g];
				if (dir == 0)
				{
					if (grp.MinLen > maxL2) break;
					if (grp.MaxLen < minL2) continue;
				}
				else
				{
					if (grp.MaxLen < minL2) break;
					if (grp.MinLen > maxL2) continue;
				}

				var state = stateBuf.AsSpan(0, grp.Blocks * lanes);
				RunLongGroup(grp, worker, l1, b, threshMul, minL2, maxL2, state);

				ref var state0 = ref MemoryMarshal.GetReference(state);
				for (var lane = 0; lane < lanes; lane++)
				{
					var l2 = grp.Lengths[lane];
					if (l2 < minL2 || l2 > maxL2) continue;
					var laneBlocks = (l2 + 63) >> 6;
					var zeros = 0;
					for (var k = 0; k < laneBlocks - 1; k++)
						zeros += BitOperations.PopCount(~Unsafe.Add(ref state0, k * lanes + lane));
					zeros += BitOperations.PopCount(
						~Unsafe.Add(ref state0, (laneBlocks - 1) * lanes + lane) & grp.LastMasks[lane]);
					if (400L * zeros < (long)threshMul * (l1 + l2)) continue;
					var score = TokenSort.ScoreFromLcs(l1, l2, zeros);
					if (score > b)
					{
						b = score;
						bestIdx = grp.OriginalIndex[lane];
						if (b == 100) return true;
						threshMul = 2 * b + 1;
						(minL2, maxL2) = TokenSort.ValidLengthRange(l1, b);
					}
				}
			}
		}
		return false;
	}

	// =========================================================================
	// ScoreAll paths: Vector512, Vector256, Scalar, LongGroups
	// =========================================================================

	void ScoreVector512<T>(Bucket<T> bkt, Worker worker, int l1, int b, int minL2, int maxL2, Span<int> scores)
		where T : unmanaged, IBinaryInteger<T>
	{
		var lanes = Vector512<T>.Count;
		var threshMul = 2 * b + 1;
		ref var lenMask0 = ref MemoryMarshal.GetArrayDataReference(bkt.LenMaskCol);
		ref var itemLen0 = ref MemoryMarshal.GetArrayDataReference(bkt.ItemLenCol);
		ref var grpMin0 = ref MemoryMarshal.GetArrayDataReference(bkt.GroupMinLen);
		ref var grpMax0 = ref MemoryMarshal.GetArrayDataReference(bkt.GroupMaxLen);
		ref var sortedToOrig0 = ref MemoryMarshal.GetArrayDataReference(_sortedToOriginal);
		ref var scores0 = ref MemoryMarshal.GetReference(scores);
		var sortedBase = bkt.SortedBase;

		// Single hoisted stack scratch (64 B) so WriteScoreGroup512 has no stackalloc and inlines cleanly.
		Span<ulong> tmp = stackalloc ulong[8];
		ref var tmpBytes = ref Unsafe.As<ulong, byte>(ref MemoryMarshal.GetReference(tmp));

		var nibbleLut = Vector512.Create(
			(byte)0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
			0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
			0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
			0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
		var lowNibble = Vector512.Create((byte)0x0F);

		foreach (var seg in bkt.Segments)
		{
			if (seg.MaxLen < minL2) continue;
			if (seg.MinLen > maxL2) break;
			var active = worker.Premultiply(seg.LocalOffset, l1, out var offsets);
			if (active == 0) continue;
			if (active < l1 && b >= 0)
			{
				var l2a = active < seg.MinLen ? seg.MinLen : active > seg.MaxLen ? seg.MaxLen : active;
				if (TokenSort.ScoreFromLcs(l1, l2a, active < l2a ? active : l2a) <= b) continue;
			}

			ref var peq0 = ref MemoryMarshal.GetArrayDataReference(seg.PeqT);
			ref var off0 = ref MemoryMarshal.GetArrayDataReference(offsets);
			var gStart = seg.Col0 / lanes;
			var gEnd = (seg.Col0 + seg.Width) / lanes;
			var gLo = gStart;
			while (gLo < gEnd && Unsafe.Add(ref grpMax0, gLo) < minL2) gLo++;
			var gHi = gEnd;
			while (gHi > gLo && Unsafe.Add(ref grpMin0, gHi - 1) > maxL2) gHi--;

			var g = gLo;
			for (; g + 2 < gHi; g += 3)
			{
				var col0 = g * lanes;
				var col1 = col0 + lanes;
				var col2 = col1 + lanes;
				var local = col0 - seg.Col0;
				var gMin = Unsafe.Add(ref grpMin0, g);

				var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
				var init1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
				var init2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col2));
				var s0 = init0;
				var s1 = init1;
				var s2 = init2;
				ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
				ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
				ref var peqCol2 = ref Unsafe.Add(ref peqCol1, lanes);
				ref var offCur = ref off0;
				ref var offEnd = ref Unsafe.Add(ref off0, active);
				while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
				{
					var off = offCur;
					offCur = ref Unsafe.Add(ref offCur, 1);
					var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
					var m1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
					var m2 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol2, off));
					var u0 = s0 & m0;
					var u1 = s1 & m1;
					var u2 = s2 & m2;
					s0 = (s0 + u0) | (s0 - u0);
					s1 = (s1 + u1) | (s1 - u1);
					s2 = (s2 + u2) | (s2 - u2);
				}

				var matched0 = Vector512.AndNot(init0, s0);
				var matched1 = Vector512.AndNot(init1, s1);
				var matched2 = Vector512.AndNot(init2, s2);
				var minLcs = b < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
				WriteScoreGroup512(matched0, col0, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
				WriteScoreGroup512(matched1, col1, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
				WriteScoreGroup512(matched2, col2, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
			}
			for (; g + 1 < gHi; g += 2)
			{
				var col0 = g * lanes;
				var col1 = col0 + lanes;
				var local = col0 - seg.Col0;
				var gMin = Unsafe.Add(ref grpMin0, g);

				var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
				var init1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
				var s0 = init0;
				var s1 = init1;
				ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
				ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
				ref var offCur = ref off0;
				ref var offEnd = ref Unsafe.Add(ref off0, active);
				while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
				{
					var off = offCur;
					offCur = ref Unsafe.Add(ref offCur, 1);
					var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
					var m1 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
					var u0 = s0 & m0;
					var u1 = s1 & m1;
					s0 = (s0 + u0) | (s0 - u0);
					s1 = (s1 + u1) | (s1 - u1);
				}

				var matched0 = Vector512.AndNot(init0, s0);
				var matched1 = Vector512.AndNot(init1, s1);
				var minLcs = b < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
				WriteScoreGroup512(matched0, col0, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
				WriteScoreGroup512(matched1, col1, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
			}
			if (g < gHi)
			{
				var col0 = g * lanes;
				var local = col0 - seg.Col0;
				var gMin = Unsafe.Add(ref grpMin0, g);
				var init0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
				var s0 = init0;
				ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
				ref var offCur = ref off0;
				ref var offEnd = ref Unsafe.Add(ref off0, active);
				while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
				{
					var m0 = Vector512.LoadUnsafe(ref Unsafe.Add(ref peqCol0, offCur));
					offCur = ref Unsafe.Add(ref offCur, 1);
					var u0 = s0 & m0;
					s0 = (s0 + u0) | (s0 - u0);
				}

				var matched0 = Vector512.AndNot(init0, s0);
				var minLcs = b < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
				WriteScoreGroup512(matched0, col0, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
			}
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void WriteScoreHitLanes<TPop>(
		ref TPop buf0, ulong hitMask, int laneShift, int col0, int l1, int b, int threshMul, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0, ref int scores0)
		where TPop : unmanaged, IBinaryInteger<TPop>
	{
		do
		{
			var lane = BitOperations.TrailingZeroCount(hitMask) >> laneShift;
			hitMask &= hitMask - 1;
			var l2 = Unsafe.Add(ref itemLen0, col0 + lane);
			if (l2 == 0) continue;
			var lcs = int.CreateTruncating(Unsafe.Add(ref buf0, lane));
			if (400 * lcs < threshMul * (l1 + l2)) continue;
			var score = TokenSort.ScoreFromLcs(l1, l2, lcs);
			if (score > b) Unsafe.Add(ref scores0, Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + lane)) = score;
		} while (hitMask != 0);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void WriteScoreGroup512<T>(
		Vector512<T> matched, int col0, int minLcs, int l1, int b, int threshMul, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0, ref int scores0, ref byte tmpBytes,
		Vector512<byte> nibbleLut, Vector512<byte> lowNibble)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (typeof(T) == typeof(byte))
		{
			var pop8 = PopCountBytes512(matched.AsByte(), nibbleLut, lowNibble).AsSByte();
			ref var buf0 = ref Unsafe.As<byte, sbyte>(ref tmpBytes);
			if (b >= 0)
			{
				var hitMask = Vector512.GreaterThan(pop8, Vector512.Create((sbyte)(minLcs - 1))).ExtractMostSignificantBits();
				if (hitMask == 0) return;
				pop8.StoreUnsafe(ref buf0);
				WriteScoreHitLanes(ref buf0, hitMask, 0, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0);
			}
			else
			{
				pop8.StoreUnsafe(ref buf0);
				WriteScoresVectorized4Byte(ref Unsafe.Add(ref itemLen0, col0), ref buf0,
					ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0), ref scores0, l1, 64);
			}
			return;
		}
		if (typeof(T) == typeof(ushort))
		{
			var pop16 = PopCount16_512(PopCountBytes512(matched.AsByte(), nibbleLut, lowNibble));
			ref var buf0 = ref Unsafe.As<byte, short>(ref tmpBytes);
			if (b >= 0)
			{
				var hitMask = Vector512.GreaterThan(pop16, Vector512.Create((short)(minLcs - 1))).ExtractMostSignificantBits();
				if (hitMask == 0) return;
				pop16.StoreUnsafe(ref buf0);
				WriteScoreHitLanes(ref buf0, hitMask, 0, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0);
			}
			else
			{
				pop16.StoreUnsafe(ref buf0);
				WriteScoresVectorized4(ref Unsafe.Add(ref itemLen0, col0), ref buf0,
					ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0), ref scores0, l1, 32);
			}
			return;
		}
		if (typeof(T) == typeof(uint))
		{
			var pop32 = PopCount32_512(PopCountBytes512(matched.AsByte(), nibbleLut, lowNibble));
			if (b >= 0)
			{
				var hitMask = Vector512.GreaterThan(pop32, Vector512.Create(minLcs - 1)).ExtractMostSignificantBits();
				if (hitMask == 0) return;
				ref var buf0 = ref Unsafe.As<byte, int>(ref tmpBytes);
				pop32.StoreUnsafe(ref buf0);
				WriteScoreHitLanes(ref buf0, hitMask, 0, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0);
			}
			else
			{
				var lo = pop32.GetLower();
				var hi = pop32.GetUpper();
				WriteScores4(lo.GetLower(), ref Unsafe.Add(ref itemLen0, col0), ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0), ref scores0, l1);
				WriteScores4(lo.GetUpper(), ref Unsafe.Add(ref itemLen0, col0 + 4), ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + 4), ref scores0, l1);
				WriteScores4(hi.GetLower(), ref Unsafe.Add(ref itemLen0, col0 + 8), ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + 8), ref scores0, l1);
				WriteScores4(hi.GetUpper(), ref Unsafe.Add(ref itemLen0, col0 + 12), ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + 12), ref scores0, l1);
			}
			return;
		}
		{
			var pop64 = Avx512BW.SumAbsoluteDifferences(PopCountBytes512(matched.AsByte(), nibbleLut, lowNibble), Vector512<byte>.Zero).AsInt64();
			if (b >= 0)
			{
				var hitMask = Vector512.GreaterThan(pop64, Vector512.Create((long)(minLcs - 1))).ExtractMostSignificantBits();
				if (hitMask == 0) return;
				ref var buf0 = ref Unsafe.As<byte, long>(ref tmpBytes);
				pop64.StoreUnsafe(ref buf0);
				WriteScoreHitLanes(ref buf0, hitMask, 0, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0);
			}
			else
			{
				var lcs8 = Avx512F.ConvertToVector256Int32(pop64);
				WriteScores4(lcs8.GetLower(), ref Unsafe.Add(ref itemLen0, col0), ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0), ref scores0, l1);
				WriteScores4(lcs8.GetUpper(), ref Unsafe.Add(ref itemLen0, col0 + 4), ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + 4), ref scores0, l1);
			}
		}
	}

	void ScoreVector256<T>(Bucket<T> bkt, Worker worker, int l1, int b, int minL2, int maxL2, Span<int> scores)
		where T : unmanaged, IBinaryInteger<T>
	{
		var lanes = Vector256<T>.Count;
		var threshMul = 2 * b + 1;
		ref var lenMask0 = ref MemoryMarshal.GetArrayDataReference(bkt.LenMaskCol);
		ref var itemLen0 = ref MemoryMarshal.GetArrayDataReference(bkt.ItemLenCol);
		ref var grpMin0 = ref MemoryMarshal.GetArrayDataReference(bkt.GroupMinLen);
		ref var grpMax0 = ref MemoryMarshal.GetArrayDataReference(bkt.GroupMaxLen);
		ref var sortedToOrig0 = ref MemoryMarshal.GetArrayDataReference(_sortedToOriginal);
		ref var scores0 = ref MemoryMarshal.GetReference(scores);
		var sortedBase = bkt.SortedBase;

		Span<ulong> tmp = stackalloc ulong[4];
		ref var tmpBytes = ref Unsafe.As<ulong, byte>(ref MemoryMarshal.GetReference(tmp));

		var nibbleLut = Vector256.Create(
			(byte)0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
			0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
		var lowNibble = Vector256.Create((byte)0x0F);

		foreach (var seg in bkt.Segments)
		{
			if (seg.MaxLen < minL2) continue;
			if (seg.MinLen > maxL2) break;
			var active = worker.Premultiply(seg.LocalOffset, l1, out var offsets);
			if (active == 0) continue;
			if (active < l1 && b >= 0)
			{
				var l2a = active < seg.MinLen ? seg.MinLen : active > seg.MaxLen ? seg.MaxLen : active;
				if (TokenSort.ScoreFromLcs(l1, l2a, active < l2a ? active : l2a) <= b) continue;
			}

			ref var peq0 = ref MemoryMarshal.GetArrayDataReference(seg.PeqT);
			ref var off0 = ref MemoryMarshal.GetArrayDataReference(offsets);
			var gStart = seg.Col0 / lanes;
			var gEnd = (seg.Col0 + seg.Width) / lanes;
			var gLo = gStart;
			while (gLo < gEnd && Unsafe.Add(ref grpMax0, gLo) < minL2) gLo++;
			var gHi = gEnd;
			while (gHi > gLo && Unsafe.Add(ref grpMin0, gHi - 1) > maxL2) gHi--;

			var g = gLo;
			for (; g + 1 < gHi; g += 2)
			{
				var col0 = g * lanes;
				var col1 = col0 + lanes;
				var local = col0 - seg.Col0;
				var gMin = Unsafe.Add(ref grpMin0, g);

				var init0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
				var init1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col1));
				var s0 = init0;
				var s1 = init1;
				ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
				ref var peqCol1 = ref Unsafe.Add(ref peqCol0, lanes);
				ref var offCur = ref off0;
				ref var offEnd = ref Unsafe.Add(ref off0, active);
				while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
				{
					var off = offCur;
					offCur = ref Unsafe.Add(ref offCur, 1);
					var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol0, off));
					var m1 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol1, off));
					var u0 = s0 & m0;
					var u1 = s1 & m1;
					s0 = (s0 + u0) | (s0 - u0);
					s1 = (s1 + u1) | (s1 - u1);
				}

				var matched0 = Vector256.AndNot(init0, s0);
				var matched1 = Vector256.AndNot(init1, s1);
				var minLcs = b < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
				WriteScoreGroup256(matched0, col0, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
				WriteScoreGroup256(matched1, col1, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
			}
			if (g < gHi)
			{
				var col0 = g * lanes;
				var local = col0 - seg.Col0;
				var gMin = Unsafe.Add(ref grpMin0, g);
				var init0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref lenMask0, col0));
				var s0 = init0;
				ref var peqCol0 = ref Unsafe.Add(ref peq0, local);
				ref var offCur = ref off0;
				ref var offEnd = ref Unsafe.Add(ref off0, active);
				while (Unsafe.IsAddressLessThan(ref offCur, ref offEnd))
				{
					var m0 = Vector256.LoadUnsafe(ref Unsafe.Add(ref peqCol0, offCur));
					offCur = ref Unsafe.Add(ref offCur, 1);
					var u0 = s0 & m0;
					s0 = (s0 + u0) | (s0 - u0);
				}

				var matched0 = Vector256.AndNot(init0, s0);
				var minLcs = b < 0 ? 0 : (threshMul * (l1 + gMin) + 399) / 400;
				WriteScoreGroup256(matched0, col0, minLcs, l1, b, threshMul, sortedBase,
					ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes, nibbleLut, lowNibble);
			}
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void WriteScoreGroup256<T>(
		Vector256<T> matched, int col0, int minLcs, int l1, int b, int threshMul, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0, ref int scores0, ref byte tmpBytes,
		Vector256<byte> nibbleLut, Vector256<byte> lowNibble)
		where T : unmanaged, IBinaryInteger<T>
	{
		if (Avx2.IsSupported)
		{
			if (typeof(T) == typeof(byte))
			{
				var pop8 = PopCountBytes256(matched.AsByte(), nibbleLut, lowNibble).AsSByte();
				ref var buf0 = ref Unsafe.As<byte, sbyte>(ref tmpBytes);
				if (b >= 0)
				{
					var hitMask = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop8, Vector256.Create((sbyte)(minLcs - 1))).AsByte());
					if (hitMask == 0) return;
					pop8.StoreUnsafe(ref buf0);
					WriteScoreHitLanes(ref buf0, hitMask, 0, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0);
				}
				else
				{
					pop8.StoreUnsafe(ref buf0);
					WriteScoresVectorized4Byte(ref Unsafe.Add(ref itemLen0, col0), ref buf0,
						ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0), ref scores0, l1, 32);
				}
				return;
			}
			if (typeof(T) == typeof(ushort))
			{
				var pop16 = PopCount16_256(PopCountBytes256(matched.AsByte(), nibbleLut, lowNibble));
				ref var buf0 = ref Unsafe.As<byte, short>(ref tmpBytes);
				if (b >= 0)
				{
					var hitMask = (uint)Avx2.MoveMask(Vector256.GreaterThan(pop16, Vector256.Create((short)(minLcs - 1))).AsByte()) & 0x5555_5555u;
					if (hitMask == 0) return;
					pop16.StoreUnsafe(ref buf0);
					WriteScoreHitLanes(ref buf0, hitMask, 1, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0);
				}
				else
				{
					pop16.StoreUnsafe(ref buf0);
					WriteScoresVectorized4(ref Unsafe.Add(ref itemLen0, col0), ref buf0,
						ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0), ref scores0, l1, 16);
				}
				return;
			}
			if (typeof(T) == typeof(uint))
			{
				var pop32 = PopCount32_256(PopCountBytes256(matched.AsByte(), nibbleLut, lowNibble));
				if (b >= 0)
				{
					var hitMask = (uint)Avx.MoveMask(Vector256.GreaterThan(pop32, Vector256.Create(minLcs - 1)).AsSingle());
					if (hitMask == 0) return;
					ref var buf0 = ref Unsafe.As<byte, int>(ref tmpBytes);
					pop32.StoreUnsafe(ref buf0);
					WriteScoreHitLanes(ref buf0, hitMask, 0, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0);
				}
				else
				{
					WriteScores4(pop32.GetLower(), ref Unsafe.Add(ref itemLen0, col0),
						ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0), ref scores0, l1);
					WriteScores4(pop32.GetUpper(), ref Unsafe.Add(ref itemLen0, col0 + 4),
						ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + 4), ref scores0, l1);
				}
				return;
			}
			{
				var pop64 = Avx2.SumAbsoluteDifferences(PopCountBytes256(matched.AsByte(), nibbleLut, lowNibble), Vector256<byte>.Zero).AsInt64();
				ref var buf0 = ref Unsafe.As<byte, long>(ref tmpBytes);
				if (b >= 0)
				{
					var hitMask = (uint)Avx.MoveMask(Vector256.GreaterThan(pop64, Vector256.Create((long)(minLcs - 1))).AsDouble());
					if (hitMask == 0) return;
					pop64.StoreUnsafe(ref buf0);
					WriteScoreHitLanes(ref buf0, hitMask, 0, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0);
				}
				else
				{
					pop64.StoreUnsafe(ref buf0);
					var lcsVec = Vector128.Create((int)buf0, (int)Unsafe.Add(ref buf0, 1),
						(int)Unsafe.Add(ref buf0, 2), (int)Unsafe.Add(ref buf0, 3));
					WriteScores4(lcsVec, ref Unsafe.Add(ref itemLen0, col0),
						ref Unsafe.Add(ref sortedToOrig0, sortedBase + col0), ref scores0, l1);
				}
				return;
			}
		}

		WriteScoreGroup256Scalar(matched, col0, l1, b, threshMul, sortedBase, ref itemLen0, ref sortedToOrig0, ref scores0, ref tmpBytes);
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	static void WriteScoreGroup256Scalar<T>(
		Vector256<T> matched, int col0, int l1, int b, int threshMul, int sortedBase,
		ref int itemLen0, ref int sortedToOrig0, ref int scores0, ref byte tmpBytes)
		where T : unmanaged, IBinaryInteger<T>
	{
		var lanes = Vector256<T>.Count;
		ref var sbuf0 = ref Unsafe.As<byte, T>(ref tmpBytes);
		matched.StoreUnsafe(ref sbuf0);
		for (var lane = 0; lane < lanes; lane++)
		{
			var l2 = Unsafe.Add(ref itemLen0, col0 + lane);
			if (l2 == 0) continue;
			var lcs = BitOperations.PopCount(ulong.CreateTruncating(Unsafe.Add(ref sbuf0, lane)));
			if (b >= 0 && 400 * lcs < threshMul * (l1 + l2)) continue;
			var score = TokenSort.ScoreFromLcs(l1, l2, lcs);
			if (score > b) Unsafe.Add(ref scores0, Unsafe.Add(ref sortedToOrig0, sortedBase + col0 + lane)) = score;
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void WriteScores4(Vector128<int> lcs4, ref int itemLen, ref int origIdx, ref int scores0, int l1)
	{
		var l2Vec = Vector128.LoadUnsafe(ref itemLen);
		var sum = Vector128.Create(l1) + l2Vec;
		var dist = sum - (lcs4 + lcs4);
		var dDist = Avx.ConvertToVector256Double(dist);
		var dSum = Avx.ConvertToVector256Double(sum);
		var ratio = (Vector256.Create(1.0) - (dDist / dSum)) * Vector256.Create(100.0);
		var rounded = Avx.ConvertToVector128Int32(Avx.RoundToNearestInteger(ratio));

		if (Unsafe.Add(ref itemLen, 0) != 0) Unsafe.Add(ref scores0, Unsafe.Add(ref origIdx, 0)) = rounded.GetElement(0);
		if (Unsafe.Add(ref itemLen, 1) != 0) Unsafe.Add(ref scores0, Unsafe.Add(ref origIdx, 1)) = rounded.GetElement(1);
		if (Unsafe.Add(ref itemLen, 2) != 0) Unsafe.Add(ref scores0, Unsafe.Add(ref origIdx, 2)) = rounded.GetElement(2);
		if (Unsafe.Add(ref itemLen, 3) != 0) Unsafe.Add(ref scores0, Unsafe.Add(ref origIdx, 3)) = rounded.GetElement(3);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void WriteScoresVectorized4Byte(ref int itemLen, ref sbyte pop8, ref int origIdx, ref int scores0, int l1, int count)
	{
		for (var i = 0; i < count; i += 4)
		{
			var lcs4 = Vector128.Create(
				(int)Unsafe.Add(ref pop8, i),
				Unsafe.Add(ref pop8, i + 1),
				Unsafe.Add(ref pop8, i + 2),
				Unsafe.Add(ref pop8, i + 3));
			WriteScores4(lcs4, ref Unsafe.Add(ref itemLen, i), ref Unsafe.Add(ref origIdx, i), ref scores0, l1);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void WriteScoresVectorized4(ref int itemLen, ref short pop16, ref int origIdx, ref int scores0, int l1, int count)
	{
		for (var i = 0; i < count; i += 4)
		{
			var lcs4 = Vector128.Create(
				(int)Unsafe.Add(ref pop16, i),
				Unsafe.Add(ref pop16, i + 1),
				Unsafe.Add(ref pop16, i + 2),
				Unsafe.Add(ref pop16, i + 3));
			WriteScores4(lcs4, ref Unsafe.Add(ref itemLen, i), ref Unsafe.Add(ref origIdx, i), ref scores0, l1);
		}
	}

	/// <summary><see cref="ScanScalar"/> for <see cref="ScoreAll(string, int, Span{int})"/>.</summary>
	void ScoreScalar(Bucket<ulong> bkt, Worker worker, int l1, int b, int minL2, int maxL2, Span<int> scores)
	{
		var lanes = Vector256<ulong>.Count;
		var threshMul = 2 * b + 1;
		foreach (var seg in bkt.Segments)
		{
			if (seg.MaxLen < minL2) continue;
			if (seg.MinLen > maxL2) break;
			var active = worker.Premultiply(seg.LocalOffset, l1, out var offsets);
			if (active == 0) continue;
			if (active < l1 && b >= 0)
			{
				var l2a = active < seg.MinLen ? seg.MinLen : active > seg.MaxLen ? seg.MaxLen : active;
				if (TokenSort.ScoreFromLcs(l1, l2a, active < l2a ? active : l2a) <= b) continue;
			}
			var peq = seg.PeqT;
			var end = seg.Col0 + seg.Width;
			for (int g = seg.Col0 / lanes, col0 = seg.Col0, local = 0; col0 < end; g++, col0 += lanes, local += lanes)
			{
				if (bkt.GroupMaxLen[g] < minL2) continue;
				if (bkt.GroupMinLen[g] > maxL2) break;

				for (var lane = 0; lane < lanes; lane++)
				{
					var l2 = bkt.ItemLenCol[col0 + lane];
					if (l2 < minL2 || l2 > maxL2) continue;
					var init = bkt.LenMaskCol[col0 + lane];
					var s = init;
					for (var j = 0; j < active; j++)
					{
						var u = s & peq[offsets[j] + local + lane];
						unchecked { s = (s + u) | (s - u); }
					}
					var lcs = BitOperations.PopCount(~s & init);
					if (b >= 0 && 400 * lcs < threshMul * (l1 + l2)) continue;
					var score = TokenSort.ScoreFromLcs(l1, l2, lcs);
					if (score > b) scores[_sortedToOriginal[bkt.SortedBase + col0 + lane]] = score;
				}
			}
		}
	}

	/// <summary><see cref="ScanLongGroups"/> for <see cref="ScoreAll(string, int, Span{int})"/>.</summary>
	void ScoreLongGroups(Worker worker, int l1, int b, int minL2, int maxL2, Span<int> scores)
	{
		var groups = _longGroups;
		if (groups[^1].MaxLen < minL2 || groups[0].MinLen > maxL2) return;
		var lanes = _longLanes;
		var stateBuf = worker.Blocks(_maxBlocks * lanes);
		var threshMul = 2 * b + 1;
		ref var scores0 = ref MemoryMarshal.GetReference(scores);

		foreach (var grp in groups)
		{
			if (grp.MaxLen < minL2) continue;
			if (grp.MinLen > maxL2) break;

			var state = stateBuf.AsSpan(0, grp.Blocks * lanes);
			RunLongGroup(grp, worker, l1, b, threshMul, minL2, maxL2, state);

			ref var state0 = ref MemoryMarshal.GetReference(state);
			for (var lane = 0; lane < lanes; lane++)
			{
				var l2 = grp.Lengths[lane];
				if (l2 < minL2 || l2 > maxL2) continue;
				var laneBlocks = (l2 + 63) >> 6;
				var zeros = 0;
				for (var k = 0; k < laneBlocks - 1; k++)
					zeros += BitOperations.PopCount(~Unsafe.Add(ref state0, k * lanes + lane));
				zeros += BitOperations.PopCount(
					~Unsafe.Add(ref state0, (laneBlocks - 1) * lanes + lane) & grp.LastMasks[lane]);
				if (b >= 0 && 400L * zeros < (long)threshMul * (l1 + l2)) continue;
				var score = TokenSort.ScoreFromLcs(l1, l2, zeros);
				if (score > b) Unsafe.Add(ref scores0, grp.OriginalIndex[lane]) = score;
			}
		}
	}

	[ThreadStatic] static Worker? _worker;

	static Worker GetWorker() => _worker ??= new Worker();

	/// <summary>Per-thread scratch buffers; content never outlives one FindBestCore or ScoreAll call.</summary>
	sealed class Worker
	{
		readonly Normalizer _normalizer = new();
		ulong[] _blocks = [];

		/// <summary>Global alphabet code of each normalized query char.</summary>
		public int[] Codes = new int[128];

		public int Normalize(string query, ushort[] charIdx) =>
			_normalizer.NormalizeToCodes(query, charIdx, ref Codes);

		/// <summary>
		/// Compacts pre-multiplied non-zero bitmask row offsets of active query chars for one
		/// segment table without branches; valid until the next call.
		/// </summary>
		int[] _offsets = new int[128];

		public int Premultiply(ushort[] localOffset, int l1, out int[] offsets)
		{
			if (_offsets.Length < l1) _offsets = new int[Math.Max(l1, _offsets.Length * 2)];
			ref var lo0 = ref MemoryMarshal.GetArrayDataReference(localOffset);
			ref var c0 = ref MemoryMarshal.GetArrayDataReference(Codes);
			ref var o0 = ref MemoryMarshal.GetArrayDataReference(_offsets);
			var active = 0;
			for (var j = 0; j < l1; j++)
			{
				int off = Unsafe.Add(ref lo0, Unsafe.Add(ref c0, j));
				Unsafe.Add(ref o0, active) = off;
				active += (int)((uint)-off >> 31);
			}
			offsets = _offsets;
			return active;
		}

		public ulong[] Blocks(int maxBlocks)
		{
			if (_blocks.Length < maxBlocks) _blocks = new ulong[maxBlocks];
			return _blocks;
		}
	}
}
