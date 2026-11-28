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

	[ThreadStatic] static Normalizer? _normalizer;

	/// <summary>
	/// Token-sort normalization: lowercase letters/digits, everything else to spaces,
	/// tokens sorted ordinally and joined with single spaces.
	/// </summary>
	/// <exception cref="ArgumentNullException"><paramref name="s"/> is null.</exception>
	public static string Normalize(string s)
	{
		ArgumentNullException.ThrowIfNull(s);
		var n = _normalizer ??= new Normalizer();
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
		var an = Normalize(a);
		var bn = Normalize(b);
		return IndelScore(an, bn);
	}

	internal static int IndelScore(ReadOnlySpan<char> a, ReadOnlySpan<char> b)
	{
		if (a.Length == 0 || b.Length == 0) return 0;
		var pat = a.Length <= b.Length ? a : b;
		var txt = a.Length <= b.Length ? b : a;
		var lcs = pat.Length <= 64 ? LcsSingle(pat, txt) : LcsMulti(pat, txt);
		return ScoreFromLcs(a.Length, b.Length, lcs);
	}

	/// <summary>
	/// RapidFuzz's normalized indel similarity, evaluated with the same double operations
	/// (<c>1 - dist / lensum</c>, then <c>* 100</c>) so that exact .5 scores round the same
	/// way. Raffinert.FuzzySharp's <c>Fuzz.Ratio</c> computes the same value. The original
	/// FuzzySharp package computes <c>(lensum - dist) / lensum</c>, which rounds a few exact
	/// .5 scores differently.
	/// </summary>
	internal static int ScoreFromLcs(int l1, int l2, int lcs)
	{
		var dist = l1 + l2 - 2 * lcs;
		return (int)Math.Round(100 * (1 - dist / (double)(l1 + l2)));
	}

	/// <summary>
	/// Highest score any pair with lengths (l1, l2) can reach, since lcs &lt;= min(l1, l2).
	/// Uses the same expression as <see cref="ScoreFromLcs"/>, so it is never below an
	/// attainable score.
	/// </summary>
	internal static int UpperBoundScore(int l1, int l2)
	{
		var minDist = l1 >= l2 ? l1 - l2 : l2 - l1;
		return (int)Math.Round(100 * (1 - minDist / (double)(l1 + l2)));
	}

	// Bit-parallel LCS (Hyyrö 2004), pattern <= 64 chars.
	static int LcsSingle(ReadOnlySpan<char> pat, ReadOnlySpan<char> txt)
	{
		var peq = new Dictionary<char, ulong>(pat.Length);
		for (var j = 0; j < pat.Length; j++)
		{
			peq.TryGetValue(pat[j], out var m);
			peq[pat[j]] = m | (1UL << j);
		}
		var mask = pat.Length == 64 ? ulong.MaxValue : (1UL << pat.Length) - 1;
		var s = mask;
		foreach (var c in txt)
		{
			peq.TryGetValue(c, out var m);
			var u = s & m;
			unchecked { s = (s + u) | (s - u); }
		}
		return BitOperations.PopCount(~s & mask);
	}

	// Multi-block bit-parallel LCS for patterns longer than 64 chars.
	static int LcsMulti(ReadOnlySpan<char> pat, ReadOnlySpan<char> txt)
	{
		var blocks = (pat.Length + 63) >> 6;
		var peq = new Dictionary<char, ulong[]>();
		for (var j = 0; j < pat.Length; j++)
		{
			if (!peq.TryGetValue(pat[j], out var m))
				peq[pat[j]] = m = new ulong[blocks];
			m[j >> 6] |= 1UL << (j & 63);
		}
		var lastMask = LastBlockMask(pat.Length);
		var s = new ulong[blocks];
		s.AsSpan().Fill(ulong.MaxValue);
		s[blocks - 1] = lastMask;
		foreach (var c in txt)
		{
			peq.TryGetValue(c, out var row);
			ulong carry = 0;
			for (var k = 0; k < blocks; k++)
			{
				var sk = s[k];
				var u = row is null ? 0 : sk & row[k];
				unchecked
				{
					// Only the addition carries across blocks: u is a bitwise subset of sk,
					// so sk - u never borrows.
					var t = sk + u;
					var c1 = t < sk ? 1UL : 0UL;
					var sum = t + carry;
					var c2 = sum < t ? 1UL : 0UL;
					carry = c1 | c2;
					s[k] = sum | (sk - u);
				}
			}
		}
		return CountZeroBits(s, lastMask);
	}

	internal static ulong LastBlockMask(int length)
	{
		var rem = length & 63;
		return rem == 0 ? ulong.MaxValue : (1UL << rem) - 1;
	}

	internal static int CountZeroBits(ReadOnlySpan<ulong> s, ulong lastMask)
	{
		var zeros = 0;
		for (var k = 0; k < s.Length - 1; k++)
			zeros += BitOperations.PopCount(~s[k]);
		zeros += BitOperations.PopCount(~s[^1] & lastMask);
		return zeros;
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
