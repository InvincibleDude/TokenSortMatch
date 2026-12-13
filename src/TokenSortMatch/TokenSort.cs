using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TokenSortMatch;

/// <summary>
/// Token-sort similarity with RapidFuzz semantics: <c>Ratio(a, b)</c> equals RapidFuzz's
/// <c>fuzz.ratio(Normalize(a), Normalize(b))</c> with banker's rounding. Normalization
/// lowercases letters/digits (culture-invariant), replaces everything else with spaces,
/// splits, sorts the tokens ordinally and re-joins with single spaces. The score is the
/// indel similarity <c>round(100 * (1 - dist / (len1 + len2)))</c>, where
/// <c>dist = len1 + len2 - 2 * LCS</c>.
/// </summary>
public static class TokenSort
{
	/// <summary>
	/// Normalized char (lowercase letter/digit, or ' ') for every UTF-16 code unit;
	/// surrogate halves map to ' '. Lowercasing is culture-invariant, so the table does not
	/// depend on the culture that happens to be current when it is built (under tr-TR,
	/// <c>char.ToLower('I')</c> is 'ı').
	/// </summary>
	internal static readonly char[] MapChar = BuildMapChar();

	static char[] BuildMapChar()
	{
		var table = new char[65536];
		for (var c = 0; c < 65536; c++)
			table[c] = char.IsLetterOrDigit((char)c) ? char.ToLowerInvariant((char)c) : ' ';
		// .NET's invariant casing leaves 'İ' (U+0130) unchanged. Unicode's simple lowercase
		// mapping gives 'i', and so do RapidFuzz and the en-US culture.
		table['\u0130'] = 'i';
		return table;
	}

	[ThreadStatic] static PairScratch? _pairScratch;

	/// <summary>
	/// Token-sort normalization: lowercase letters/digits, everything else to spaces,
	/// tokens sorted ordinally and joined with single spaces.
	/// </summary>
	/// <exception cref="ArgumentNullException"><paramref name="s"/> is null.</exception>
	public static string Normalize(string s)
	{
		ArgumentNullException.ThrowIfNull(s);
		var n = (_pairScratch ??= new PairScratch()).NormA;
		var len = n.Normalize(s);
		return len == 0 ? string.Empty : new string(n.Buffer, 0, len);
	}

	/// <summary>
	/// Token-sort indel similarity in [0, 100]. Returns 0 when either side normalizes
	/// to the empty string.
	/// </summary>
	/// <exception cref="ArgumentNullException">Either argument is null.</exception>
	public static int Ratio(string a, string b)
	{
		ArgumentNullException.ThrowIfNull(a);
		ArgumentNullException.ThrowIfNull(b);
		var scratch = _pairScratch ??= new PairScratch();
		var lenA = scratch.NormA.Normalize(a);
		var lenB = scratch.NormB.Normalize(b);
		if (lenA == 0 || lenB == 0) return 0;
		return IndelScore(
			scratch.NormA.Buffer.AsSpan(0, lenA),
			scratch.NormB.Buffer.AsSpan(0, lenB),
			scratch);
	}

	internal static int IndelScore(ReadOnlySpan<char> a, ReadOnlySpan<char> b, PairScratch scratch)
	{
		if (a.Length == 0 || b.Length == 0) return 0;
		var origLenA = a.Length;
		var origLenB = b.Length;

		// Common prefix and suffix do not affect LCS/indel distance; stripping them often
		// drops multi-block strings into LcsSingle or finishes immediately.
		var prefix = a.CommonPrefixLength(b);
		if (prefix == origLenA && prefix == origLenB) return 100;
		a = a[prefix..];
		b = b[prefix..];
		var suffix = 0;
		var maxSuffix = Math.Min(a.Length, b.Length);
		if (maxSuffix > 0)
		{
			ref var aEnd = ref Unsafe.Add(ref MemoryMarshal.GetReference(a), a.Length - 1);
			ref var bEnd = ref Unsafe.Add(ref MemoryMarshal.GetReference(b), b.Length - 1);
			while (suffix < maxSuffix && Unsafe.Subtract(ref aEnd, suffix) == Unsafe.Subtract(ref bEnd, suffix))
				suffix++;
			if (suffix > 0)
			{
				a = a[..^suffix];
				b = b[..^suffix];
			}
		}
		var affix = prefix + suffix;
		if (a.Length == 0 || b.Length == 0)
			return ScoreFromLcs(origLenA, origLenB, affix);

		var pat = a.Length <= b.Length ? a : b;
		var txt = a.Length <= b.Length ? b : a;
		var lcs = affix + (pat.Length <= 64 ? LcsSingle(pat, txt) : LcsMulti(pat, txt, scratch));
		return ScoreFromLcs(origLenA, origLenB, lcs);
	}

	/// <summary>
	/// RapidFuzz's normalized indel similarity, evaluated with the same double operations
	/// (<c>1 - dist / lensum</c>, then <c>* 100</c>) so that exact .5 scores round the same
	/// way. Raffinert.FuzzySharp's <c>Fuzz.Ratio</c> computes the same value. The original
	/// FuzzySharp package computes <c>(lensum - dist) / lensum</c>, which rounds a few exact
	/// .5 scores differently.
	/// </summary>
	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	internal static int ScoreFromLcs(int l1, int l2, int lcs)
	{
		var dist = l1 + l2 - 2 * lcs;
		return RoundScore(dist, l1 + l2);
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static int RoundScore(int distance, int lengthSum)
	{
		var rounded = Math.Round(100 * (1 - distance / (double)lengthSum));
#if NET9_0_OR_GREATER
		// Valid scores are in [0, 100], so a saturating conversion adds only checks.
		return double.ConvertToIntegerNative<int>(rounded);
#else
		return (int)rounded;
#endif
	}

	/// <summary>
	/// Highest score any pair with lengths (l1, l2) can reach, since lcs &lt;= min(l1, l2).
	/// Uses the same expression as <see cref="ScoreFromLcs"/>, so it is never below an
	/// attainable score.
	/// </summary>
	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	internal static int UpperBoundScore(int l1, int l2)
	{
		var minDist = l1 >= l2 ? l1 - l2 : l2 - l1;
		return RoundScore(minDist, l1 + l2);
	}

	/// <summary>
	/// Exact inclusive length interval <c>[MinL2, MaxL2]</c> of item lengths whose
	/// <see cref="UpperBoundScore"/> against <paramref name="l1"/> strictly exceeds
	/// <paramref name="b"/>. Because <see cref="UpperBoundScore"/> is unimodal and monotonic
	/// on each side of <paramref name="l1"/>, every length outside this interval is guaranteed
	/// unable to beat <paramref name="b"/>.
	/// </summary>
	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	internal static (int MinL2, int MaxL2) ValidLengthRange(int l1, int b)
	{
		if (b < 0) return (1, int.MaxValue);
		if (b >= 100) return (int.MaxValue, -1);

		// To round above b, 400 * min(l1, l2) must reach (2*b + 1) * (l1 + l2).
		// Solve on each side of l1. Only a zero remainder lands on a half point
		// and needs the original floating-point expression to decide inclusion.
		var twoB1 = 2 * b + 1;
		var comp = 400 - twoB1;
		var (lo, loRem) = Math.DivRem((long)twoB1 * l1, comp);
		var (hi, hiRem) = Math.DivRem((long)comp * l1, twoB1);
		var minL2 = (int)lo + 1;
		if (loRem == 0 && UpperBoundScore(l1, (int)lo) > b) minL2--;
		var maxL2 = (int)Math.Min(hi, int.MaxValue - l1);
		if (hiRem == 0 && hi == maxL2 && UpperBoundScore(l1, maxL2) <= b) maxL2--;
		return (minL2, maxL2);
	}

	// Bit-parallel LCS (Hyyrö 2004), pattern <= 64 chars. Uses a stack-allocated 128-slot
	// open-addressed table (load factor <= 0.5; normalized chars are never '\0').
	static int LcsSingle(ReadOnlySpan<char> pat, ReadOnlySpan<char> txt)
	{
		const int TableMask = 127;
		Span<char> keys = stackalloc char[128];
		keys.Clear();
		Span<ulong> vals = stackalloc ulong[128];
		ref var k0 = ref MemoryMarshal.GetReference(keys);
		ref var v0 = ref MemoryMarshal.GetReference(vals);
		ref var pat0 = ref MemoryMarshal.GetReference(pat);
		for (var j = 0; j < pat.Length; j++)
		{
			var c = Unsafe.Add(ref pat0, j);
			var h = (int)(((uint)c * 2654435769u) >> 25);
			while (true)
			{
				var kc = Unsafe.Add(ref k0, h);
				if (kc == c)
				{
					Unsafe.Add(ref v0, h) |= 1UL << j;
					break;
				}
				if (kc == '\0')
				{
					Unsafe.Add(ref k0, h) = c;
					Unsafe.Add(ref v0, h) = 1UL << j;
					break;
				}
				h = (h + 1) & TableMask;
			}
		}
		var mask = pat.Length == 64 ? ulong.MaxValue : (1UL << pat.Length) - 1;
		var s = mask;
		ref var txt0 = ref MemoryMarshal.GetReference(txt);
		for (var i = 0; i < txt.Length; i++)
		{
			var c = Unsafe.Add(ref txt0, i);
			var h = (int)(((uint)c * 2654435769u) >> 25);
			ulong m;
			while (true)
			{
				var kc = Unsafe.Add(ref k0, h);
				if (kc == c) { m = Unsafe.Add(ref v0, h); break; }
				if (kc == '\0') goto NextChar;
				h = (h + 1) & TableMask;
			}
			var u = s & m;
			unchecked { s = (s + u) | (s - u); }
		NextChar:;
		}
		return BitOperations.PopCount(~s & mask);
	}

	// Multi-block bit-parallel LCS for patterns longer than 64 chars, allocation-free after
	// warm-up using scratch buffers.
	static int LcsMulti(ReadOnlySpan<char> pat, ReadOnlySpan<char> txt, PairScratch scratch)
	{
		var blocks = (pat.Length + 63) >> 6;
		// Power-of-two table at least 2x pattern length (capped at 131072, > 2x BMP size).
		var minSlots = pat.Length >= 65536 ? 131072 : Math.Max(64, pat.Length * 2);
		var tableSize = (int)BitOperations.RoundUpToPowerOf2((uint)minSlots);
		var shift = 32 - BitOperations.TrailingZeroCount((uint)tableSize);
		var tableMask = tableSize - 1;
		scratch.EnsureHash(tableSize);
		scratch.EnsureState(blocks);
		var keys = scratch.Keys;
		var rows = scratch.Rows;
		keys.AsSpan(0, tableSize).Clear();
		ref var k0 = ref MemoryMarshal.GetArrayDataReference(keys);
		ref var r0 = ref MemoryMarshal.GetArrayDataReference(rows);
		ref var pat0 = ref MemoryMarshal.GetReference(pat);

		// Single pass over pat: assign each distinct char a contiguous row offset (row * blocks)
		// and populate its bitmask directly, growing and zeroing rows lazily as distinct chars appear.
		var peq = scratch.Peq;
		ref var peq0 = ref MemoryMarshal.GetArrayDataReference(peq);
		var nextRowOff = 0;
		for (var j = 0; j < pat.Length; j++)
		{
			var c = Unsafe.Add(ref pat0, j);
			var h = (int)(((uint)c * 2654435769u) >> shift);
			int rowOff;
			while (true)
			{
				var kc = Unsafe.Add(ref k0, h);
				if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
				if (kc == '\0')
				{
					rowOff = nextRowOff;
					nextRowOff = checked(rowOff + blocks);
					if (nextRowOff > peq.Length)
					{
						peq = scratch.GrowPeq(nextRowOff);
						peq0 = ref MemoryMarshal.GetArrayDataReference(peq);
					}
					Unsafe.Add(ref k0, h) = c;
					Unsafe.Add(ref r0, h) = rowOff;
					for (var k = 0; k < blocks; k++)
						Unsafe.Add(ref peq0, rowOff + k) = 0;
					break;
				}
				h = (h + 1) & tableMask;
			}
			Unsafe.Add(ref peq0, rowOff + (j >> 6)) |= 1UL << (j & 63);
		}

		var lastMask = LastBlockMask(pat.Length);
		ref var txt0 = ref MemoryMarshal.GetReference(txt);
		switch (blocks)
		{
			case 2:
			{
				var s0 = ulong.MaxValue;
				var s1 = lastMask;
				for (var i = 0; i < txt.Length; i++)
				{
					var c = Unsafe.Add(ref txt0, i);
					var h = (int)(((uint)c * 2654435769u) >> shift);
					int rowOff;
					while (true)
					{
						var kc = Unsafe.Add(ref k0, h);
						if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
						if (kc == '\0') goto Next2;
						h = (h + 1) & tableMask;
					}
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					StepFirst(ref s0, row0, out var carry);
					StepLast(ref s1, Unsafe.Add(ref row0, 1), carry);
				Next2:;
				}
				return BitOperations.PopCount(~s0) + BitOperations.PopCount(~s1 & lastMask);
			}
			case 3:
			{
				var s0 = ulong.MaxValue;
				var s1 = ulong.MaxValue;
				var s2 = lastMask;
				for (var i = 0; i < txt.Length; i++)
				{
					var c = Unsafe.Add(ref txt0, i);
					var h = (int)(((uint)c * 2654435769u) >> shift);
					int rowOff;
					while (true)
					{
						var kc = Unsafe.Add(ref k0, h);
						if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
						if (kc == '\0') goto Next3;
						h = (h + 1) & tableMask;
					}
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					StepFirst(ref s0, row0, out var carry);
					StepMid(ref s1, Unsafe.Add(ref row0, 1), ref carry);
					StepLast(ref s2, Unsafe.Add(ref row0, 2), carry);
				Next3:;
				}
				return BitOperations.PopCount(~s0) + BitOperations.PopCount(~s1)
					+ BitOperations.PopCount(~s2 & lastMask);
			}
			case 4:
			{
				var s0 = ulong.MaxValue;
				var s1 = ulong.MaxValue;
				var s2 = ulong.MaxValue;
				var s3 = lastMask;
				for (var i = 0; i < txt.Length; i++)
				{
					var c = Unsafe.Add(ref txt0, i);
					var h = (int)(((uint)c * 2654435769u) >> shift);
					int rowOff;
					while (true)
					{
						var kc = Unsafe.Add(ref k0, h);
						if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
						if (kc == '\0') goto Next4;
						h = (h + 1) & tableMask;
					}
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					StepFirst(ref s0, row0, out var carry);
					StepMid(ref s1, Unsafe.Add(ref row0, 1), ref carry);
					StepMid(ref s2, Unsafe.Add(ref row0, 2), ref carry);
					StepLast(ref s3, Unsafe.Add(ref row0, 3), carry);
				Next4:;
				}
				return BitOperations.PopCount(~s0) + BitOperations.PopCount(~s1)
					+ BitOperations.PopCount(~s2) + BitOperations.PopCount(~s3 & lastMask);
			}
			case 5:
			{
				var s0 = ulong.MaxValue;
				var s1 = ulong.MaxValue;
				var s2 = ulong.MaxValue;
				var s3 = ulong.MaxValue;
				var s4 = lastMask;
				for (var i = 0; i < txt.Length; i++)
				{
					var c = Unsafe.Add(ref txt0, i);
					var h = (int)(((uint)c * 2654435769u) >> shift);
					int rowOff;
					while (true)
					{
						var kc = Unsafe.Add(ref k0, h);
						if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
						if (kc == '\0') goto Next5;
						h = (h + 1) & tableMask;
					}
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					StepFirst(ref s0, row0, out var carry);
					StepMid(ref s1, Unsafe.Add(ref row0, 1), ref carry);
					StepMid(ref s2, Unsafe.Add(ref row0, 2), ref carry);
					StepMid(ref s3, Unsafe.Add(ref row0, 3), ref carry);
					StepLast(ref s4, Unsafe.Add(ref row0, 4), carry);
				Next5:;
				}
				return BitOperations.PopCount(~s0) + BitOperations.PopCount(~s1)
					+ BitOperations.PopCount(~s2) + BitOperations.PopCount(~s3)
					+ BitOperations.PopCount(~s4 & lastMask);
			}
			case 6:
			{
				var s0 = ulong.MaxValue;
				var s1 = ulong.MaxValue;
				var s2 = ulong.MaxValue;
				var s3 = ulong.MaxValue;
				var s4 = ulong.MaxValue;
				var s5 = lastMask;
				for (var i = 0; i < txt.Length; i++)
				{
					var c = Unsafe.Add(ref txt0, i);
					var h = (int)(((uint)c * 2654435769u) >> shift);
					int rowOff;
					while (true)
					{
						var kc = Unsafe.Add(ref k0, h);
						if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
						if (kc == '\0') goto Next6;
						h = (h + 1) & tableMask;
					}
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					StepFirst(ref s0, row0, out var carry);
					StepMid(ref s1, Unsafe.Add(ref row0, 1), ref carry);
					StepMid(ref s2, Unsafe.Add(ref row0, 2), ref carry);
					StepMid(ref s3, Unsafe.Add(ref row0, 3), ref carry);
					StepMid(ref s4, Unsafe.Add(ref row0, 4), ref carry);
					StepLast(ref s5, Unsafe.Add(ref row0, 5), carry);
				Next6:;
				}
				return BitOperations.PopCount(~s0) + BitOperations.PopCount(~s1)
					+ BitOperations.PopCount(~s2) + BitOperations.PopCount(~s3)
					+ BitOperations.PopCount(~s4) + BitOperations.PopCount(~s5 & lastMask);
			}
			case 7:
			{
				var s0 = ulong.MaxValue;
				var s1 = ulong.MaxValue;
				var s2 = ulong.MaxValue;
				var s3 = ulong.MaxValue;
				var s4 = ulong.MaxValue;
				var s5 = ulong.MaxValue;
				var s6 = lastMask;
				for (var i = 0; i < txt.Length; i++)
				{
					var c = Unsafe.Add(ref txt0, i);
					var h = (int)(((uint)c * 2654435769u) >> shift);
					int rowOff;
					while (true)
					{
						var kc = Unsafe.Add(ref k0, h);
						if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
						if (kc == '\0') goto Next7;
						h = (h + 1) & tableMask;
					}
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					StepFirst(ref s0, row0, out var carry);
					StepMid(ref s1, Unsafe.Add(ref row0, 1), ref carry);
					StepMid(ref s2, Unsafe.Add(ref row0, 2), ref carry);
					StepMid(ref s3, Unsafe.Add(ref row0, 3), ref carry);
					StepMid(ref s4, Unsafe.Add(ref row0, 4), ref carry);
					StepMid(ref s5, Unsafe.Add(ref row0, 5), ref carry);
					StepLast(ref s6, Unsafe.Add(ref row0, 6), carry);
				Next7:;
				}
				return BitOperations.PopCount(~s0) + BitOperations.PopCount(~s1)
					+ BitOperations.PopCount(~s2) + BitOperations.PopCount(~s3)
					+ BitOperations.PopCount(~s4) + BitOperations.PopCount(~s5)
					+ BitOperations.PopCount(~s6 & lastMask);
			}
			case 8:
			{
				var s0 = ulong.MaxValue;
				var s1 = ulong.MaxValue;
				var s2 = ulong.MaxValue;
				var s3 = ulong.MaxValue;
				var s4 = ulong.MaxValue;
				var s5 = ulong.MaxValue;
				var s6 = ulong.MaxValue;
				var s7 = lastMask;
				for (var i = 0; i < txt.Length; i++)
				{
					var c = Unsafe.Add(ref txt0, i);
					var h = (int)(((uint)c * 2654435769u) >> shift);
					int rowOff;
					while (true)
					{
						var kc = Unsafe.Add(ref k0, h);
						if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
						if (kc == '\0') goto Next8;
						h = (h + 1) & tableMask;
					}
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					StepFirst(ref s0, row0, out var carry);
					StepMid(ref s1, Unsafe.Add(ref row0, 1), ref carry);
					StepMid(ref s2, Unsafe.Add(ref row0, 2), ref carry);
					StepMid(ref s3, Unsafe.Add(ref row0, 3), ref carry);
					StepMid(ref s4, Unsafe.Add(ref row0, 4), ref carry);
					StepMid(ref s5, Unsafe.Add(ref row0, 5), ref carry);
					StepMid(ref s6, Unsafe.Add(ref row0, 6), ref carry);
					StepLast(ref s7, Unsafe.Add(ref row0, 7), carry);
				Next8:;
				}
				return BitOperations.PopCount(~s0) + BitOperations.PopCount(~s1)
					+ BitOperations.PopCount(~s2) + BitOperations.PopCount(~s3)
					+ BitOperations.PopCount(~s4) + BitOperations.PopCount(~s5)
					+ BitOperations.PopCount(~s6) + BitOperations.PopCount(~s7 & lastMask);
			}
			default:
			{
				var sSpan = scratch.State.AsSpan(0, blocks);
				sSpan.Fill(ulong.MaxValue);
				sSpan[blocks - 1] = lastMask;
				ref var s0 = ref MemoryMarshal.GetReference(sSpan);
				for (var i = 0; i < txt.Length; i++)
				{
					var c = Unsafe.Add(ref txt0, i);
					var h = (int)(((uint)c * 2654435769u) >> shift);
					int rowOff;
					while (true)
					{
						var kc = Unsafe.Add(ref k0, h);
						if (kc == c) { rowOff = Unsafe.Add(ref r0, h); break; }
						if (kc == '\0') goto NextMultiChar;
						h = (h + 1) & tableMask;
					}
					ref var row0 = ref Unsafe.Add(ref peq0, rowOff);
					ulong carry = 0;
					for (var k = 0; k < blocks; k++)
						StepMid(ref Unsafe.Add(ref s0, k), Unsafe.Add(ref row0, k), ref carry);
				NextMultiChar:;
				}
				return CountZeroBits(sSpan, lastMask);
			}
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void StepFirst(ref ulong s, ulong m, out ulong carry)
	{
		var sk = s;
		var u = sk & m;
		unchecked
		{
			var sum = sk + u;
			carry = (u | (sk & ~sum)) >>> 63;
			s = sum | (sk - u);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void StepMid(ref ulong s, ulong m, ref ulong carry)
	{
		var sk = s;
		var u = sk & m;
		unchecked
		{
			var sum = sk + u + carry;
			carry = (u | (sk & ~sum)) >>> 63;
			s = sum | (sk - u);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static void StepLast(ref ulong s, ulong m, ulong carry)
	{
		var sk = s;
		var u = sk & m;
		unchecked
		{
			var sum = sk + u + carry;
			s = sum | (sk - u);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	internal static ulong LastBlockMask(int length)
	{
		var rem = length & 63;
		return rem == 0 ? ulong.MaxValue : (1UL << rem) - 1;
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	internal static int CountZeroBits(ReadOnlySpan<ulong> s, ulong lastMask)
	{
		var zeros = 0;
		for (var k = 0; k < s.Length - 1; k++)
			zeros += BitOperations.PopCount(~s[k]);
		zeros += BitOperations.PopCount(~s[^1] & lastMask);
		return zeros;
	}

	internal sealed class PairScratch
	{
		public readonly Normalizer NormA = new();
		public readonly Normalizer NormB = new();
		public char[] Keys = new char[256];
		public int[] Rows = new int[256];
		public ulong[] Peq = new ulong[256];
		public ulong[] State = new ulong[16];

		public void EnsureHash(int size)
		{
			if (Keys.Length < size)
			{
				Keys = new char[size];
				Rows = new int[size];
			}
		}

		public void EnsureState(int blocks)
		{
			if (State.Length < blocks) State = new ulong[Math.Max(blocks, State.Length * 2)];
		}

		[MethodImpl(MethodImplOptions.NoInlining)]
		public ulong[] GrowPeq(int required)
		{
			var next = Math.Max((long)required, (long)Peq.Length * 2);
			var newLen = (int)Math.Min(next, Array.MaxLength);
			if (newLen < required) newLen = required;
			Array.Resize(ref Peq, newLen);
			return Peq;
		}
	}
}

/// <summary>
/// Reusable token-sort normalizer; allocation-free after warm-up.
/// </summary>
internal sealed class Normalizer
{
	readonly struct Token(ulong prefix, int start, int len)
	{
		public readonly ulong Prefix = prefix;
		public readonly int Start = start;
		public readonly int Len = len;
	}

	char[] _mapped = new char[128];
	Token[] _tokens = new Token[65];

	/// <summary>Normalized output; valid for the length returned by <see cref="Normalize"/>.</summary>
	public char[] Buffer = new char[128];

	void Grow(int len)
	{
		var cap = Math.Max(len, _mapped.Length * 2);
		_mapped = new char[cap];
		Buffer = new char[cap];
		_tokens = new Token[cap / 2 + 1];
	}

	/// <summary>
	/// Fused char-map + tokenize + ordinal token sort into <see cref="_mapped"/> and
	/// <see cref="_tokens"/>. Returns the token count.
	/// </summary>
	int TokenizeAndSort(string s)
	{
		var len = s.Length;
		if (len == 0) return 0;
		if (_mapped.Length < len) Grow(len);

		ref var s0 = ref MemoryMarshal.GetReference(s.AsSpan());
		ref var map0 = ref MemoryMarshal.GetArrayDataReference(_mapped);
		ref var tab0 = ref MemoryMarshal.GetArrayDataReference(TokenSort.MapChar);
		ref var tok0 = ref MemoryMarshal.GetArrayDataReference(_tokens);

		var ntok = 0;
		var i = 0;
		while (i < len)
		{
			var ch = Unsafe.Add(ref tab0, Unsafe.Add(ref s0, i));
			if (ch == ' ') { i++; continue; }
			var start = i;
			Unsafe.Add(ref map0, i) = ch;
			var prefix = (ulong)ch << 48;
			i++;
			if (i < len)
			{
				ch = Unsafe.Add(ref tab0, Unsafe.Add(ref s0, i));
				if (ch != ' ')
				{
					Unsafe.Add(ref map0, i) = ch;
					prefix |= (ulong)ch << 32;
					i++;
					if (i < len)
					{
						ch = Unsafe.Add(ref tab0, Unsafe.Add(ref s0, i));
						if (ch != ' ')
						{
							Unsafe.Add(ref map0, i) = ch;
							prefix |= (ulong)ch << 16;
							i++;
							if (i < len)
							{
								ch = Unsafe.Add(ref tab0, Unsafe.Add(ref s0, i));
								if (ch != ' ')
								{
									Unsafe.Add(ref map0, i) = ch;
									prefix |= ch;
									i++;
									while (i < len)
									{
										ch = Unsafe.Add(ref tab0, Unsafe.Add(ref s0, i));
										if (ch == ' ') break;
										Unsafe.Add(ref map0, i) = ch;
										i++;
									}
								}
							}
						}
					}
				}
			}
			Unsafe.Add(ref tok0, ntok++) = new Token(prefix, start, i - start);
			i++;
		}
		if (ntok <= 1) return ntok;

		// Sort tokens ordinally. Every token char is a letter/digit (>= '0' > 0), so zero-padded
		// 4-char Prefix resolves >99% of comparisons with a single ulong compare; only tokens
		// sharing a 4-char prefix compare their tails. Shell sort (Knuth gaps) avoids O(n^2) on
		// long multi-word strings while keeping straight insertion sort for <= 16 tokens.
		var span = _mapped.AsSpan();
		var gap = 1;
		if (ntok > 16)
		{
			while (gap < ntok / 3) gap = gap * 3 + 1;
		}
		for (; gap >= 1; gap /= 3)
		{
			for (var k = gap; k < ntok; k++)
			{
				var tk = Unsafe.Add(ref tok0, k);
				var kPrefix = tk.Prefix;
				var ks = tk.Start;
				var kl = tk.Len;
				var j = k - gap;
				while (j >= 0)
				{
					var tj = Unsafe.Add(ref tok0, j);
					if (tj.Prefix < kPrefix) break;
					if (tj.Prefix == kPrefix)
					{
						if (tj.Len <= 4) break;
						if (kl > 4 && span.Slice(tj.Start + 4, tj.Len - 4)
							.SequenceCompareTo(span.Slice(ks + 4, kl - 4)) <= 0)
							break;
					}
					Unsafe.Add(ref tok0, j + gap) = tj;
					j -= gap;
				}
				Unsafe.Add(ref tok0, j + gap) = tk;
			}
		}
		return ntok;
	}

	/// <summary>Writes the normalized form of <paramref name="s"/> into <see cref="Buffer"/>.</summary>
	/// <returns>The normalized length (0 for strings with no letter/digit tokens).</returns>
	public int Normalize(string s)
	{
		var ntok = TokenizeAndSort(s);
		if (ntok == 0) return 0;

		ref var map0 = ref MemoryMarshal.GetArrayDataReference(_mapped);
		ref var dest0 = ref MemoryMarshal.GetArrayDataReference(Buffer);
		ref var tok0 = ref MemoryMarshal.GetArrayDataReference(_tokens);

		var t0 = tok0;
		var pos = t0.Len;
		Unsafe.CopyBlockUnaligned(
			ref Unsafe.As<char, byte>(ref dest0),
			ref Unsafe.As<char, byte>(ref Unsafe.Add(ref map0, t0.Start)),
			(uint)(pos << 1));

		for (var k = 1; k < ntok; k++)
		{
			Unsafe.Add(ref dest0, pos++) = ' ';
			var tk = Unsafe.Add(ref tok0, k);
			var tlen = tk.Len;
			Unsafe.CopyBlockUnaligned(
				ref Unsafe.As<char, byte>(ref Unsafe.Add(ref dest0, pos)),
				ref Unsafe.As<char, byte>(ref Unsafe.Add(ref map0, tk.Start)),
				(uint)(tlen << 1));
			pos += tlen;
		}
		return pos;
	}

	/// <summary>
	/// Normalizes <paramref name="s"/> directly into global alphabet <paramref name="codes"/>
	/// via <paramref name="charIdx"/>, skipping the intermediate <see cref="Buffer"/> pass.
	/// </summary>
	public int NormalizeToCodes(string s, ushort[] charIdx, ref int[] codes)
	{
		var ntok = TokenizeAndSort(s);
		if (ntok == 0) return 0;

		if (codes.Length < s.Length)
			codes = new int[Math.Max(s.Length, codes.Length * 2)];

		ref var map0 = ref MemoryMarshal.GetArrayDataReference(_mapped);
		ref var tok0 = ref MemoryMarshal.GetArrayDataReference(_tokens);
		ref var idx0 = ref MemoryMarshal.GetArrayDataReference(charIdx);
		ref var dst0 = ref MemoryMarshal.GetArrayDataReference(codes);
		int spaceCode = Unsafe.Add(ref idx0, ' ');

		var pos = 0;
		for (var k = 0; k < ntok; k++)
		{
			if (k > 0) Unsafe.Add(ref dst0, pos++) = spaceCode;
			var tk = Unsafe.Add(ref tok0, k);
			var st = tk.Start;
			var end = st + tk.Len;
			for (var i = st; i < end; i++)
				Unsafe.Add(ref dst0, pos++) = Unsafe.Add(ref idx0, Unsafe.Add(ref map0, i));
		}
		return pos;
	}
}
