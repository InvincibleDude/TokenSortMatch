namespace TokenSortMatch.Tests;

public class ByteLevenshteinTests
{
	// Independent Wagner–Fischer recurrence, one row of integer edit counts.
	static int Oracle(byte[] a, byte[] b)
	{
		var row = new int[b.Length + 1];
		for (var j = 0; j <= b.Length; j++) row[j] = j;
		for (var i = 0; i < a.Length; i++)
		{
			var diagonal = row[0]++;
			for (var j = 0; j < b.Length; j++)
			{
				var above = row[j + 1];
				row[j + 1] = Math.Min(1 + Math.Min(above, row[j]), diagonal + (a[i] == b[j] ? 0 : 1));
				diagonal = above;
			}
		}
		return row[^1];
	}

	static void Check(byte[][] items)
	{
		var index = new ByteLevenshtein(items);
		var expected = items.Select(_ => new int[items.Length]).ToArray();
		var pairs = new List<int>();
		for (var i = 0; i < items.Length; i++)
			for (var j = i + 1; j < items.Length; j++)
			{
				var distance = Oracle(items[i], items[j]);
				pairs.Add(distance);
				expected[i][j] = expected[j][i] = distance;
				Assert.Equal(distance, ByteLevenshtein.Distance(items[i], items[j]));
			}
		Assert.Equal(pairs, ByteLevenshtein.AllPairs(items));
		var buffer = new int[items.Length + 1];
		for (var i = 0; i < items.Length; i++)
		{
			Array.Fill(buffer, -1);
			index.DistanceAll(items[i], buffer);
			Assert.Equal(expected[i], buffer[..^1]);
			Assert.Equal(-1, buffer[^1]);
		}
	}

	[Fact]
	public void Each_byte_edit_costs_one_without_preprocessing()
	{
		Assert.Equal(0, ByteLevenshtein.Distance([], []));
		Assert.Equal(1, ByteLevenshtein.Distance("cat"u8, "cut"u8));
		Assert.Equal(2, ByteLevenshtein.Distance("a"u8, "A!"u8));
		Assert.Equal(2, ByteLevenshtein.Distance("a b"u8, "b a"u8));
		Assert.Equal(2, ByteLevenshtein.Distance("é"u8, []));
		Assert.Equal(1, ByteLevenshtein.Distance([0, 255, 0], [0, 0]));
		Check([[], "é"u8.ToArray(), "e"u8.ToArray(), "e\u0301"u8.ToArray(), [], "Й!"u8.ToArray(),
			[0, 128, 255], [0, 128, 255], [0], "a b"u8.ToArray(), "b a"u8.ToArray()]);
	}

	[Fact]
	public void Mixed_lengths_and_partial_vectors_match_the_oracle_in_original_order()
	{
		var random = new Random(5731);
		byte[] Word(int length) => Enumerable.Range(0, length).Select(_ => (byte)random.Next(5)).ToArray();
		int[] boundaries = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 193, 350, 1031];
		var items = boundaries.Select(Word).ToList();
		foreach (var (count, length) in new[] { (65, 8), (33, 16), (17, 32), (9, 64), (9, 131) })
			for (var i = 0; i < count; i++) items.Add(Word(length));
		var shuffled = items.ToArray();
		random.Shuffle(shuffled);
		Check(shuffled);
	}

	[Fact]
	public void Carries_cross_full_blocks_for_repeats_and_the_full_byte_alphabet()
	{
		var bytes = Enumerable.Range(0, 256).Select(i => (byte)i).ToArray();
		var run = Enumerable.Repeat((byte)255, 385).ToArray();
		Check([run, run[..64], run[..65], run[..129], [1, .. run, 2], [.. run[..64], 0, .. run[64..]],
			bytes, [.. bytes[1..], 0], [.. bytes, .. bytes], [.. run, .. bytes], new byte[4097]]);
	}

	[Fact]
	public void Reused_queries_carry_across_blocks_and_reset_after_nonempty_input()
	{
		var source = Enumerable.Range(0, 513).Select(i => (byte)(i % 5)).ToArray();
		foreach (var length in new[] { 128, 129, 256, 257, 512, 513 })
		{
			var item = source[..length];
			var changed = item.ToArray();
			for (var i = 63; i < length; i += 64)
			{
				changed[i] = 255;
				if (i + 1 < length) changed[i + 1] = 0;
			}
			Check([item, changed, [], item[1..]]);
		}
	}

	[Fact]
	public void Two_block_batches_and_partial_long_groups_preserve_pair_order()
	{
		var random = new Random(4281);
		var lengths = Enumerable.Range(0, 27).Select(i => 65 + i * 17 % 64)
			.Concat([0, 64, 128, 129, 192, 257, 513]);
		var items = lengths.Select(length =>
		{
			var bytes = new byte[length];
			random.NextBytes(bytes);
			return bytes;
		}).ToArray();
		random.Shuffle(items);
		Check(items);
	}

	[Fact]
	public void Multiple_mask_segments_and_absent_query_bytes()
	{
		var items = Enumerable.Range(0, 321).Select(i => new byte[] { (byte)i, (byte)(i >> 8), 0 }).ToArray();
		var index = new ByteLevenshtein(items);
		byte[] query = [7, 0, 0, 99, 200];
		Assert.Equal(items.Select(x => Oracle(x, query)), index.DistanceAll(query));
		Check(items);
	}

	[Fact]
	public void Index_snapshots_items_and_rejects_short_destinations()
	{
		byte[][] items = [[1, 2], [], [1, 3]];
		var index = new ByteLevenshtein(items);
		items[0][0] = 9;
		items[2] = [];
		Assert.Equal(3, index.Count);
		Assert.Equal([0, 2, 1], index.DistanceAll([1, 2]));
		Assert.Equal([1, 3, 2], index.DistanceAll([1, 99, 2]));
		Assert.Throws<ArgumentException>(() => index.DistanceAll([], new int[2]));
		Assert.Empty(new ByteLevenshtein([]).DistanceAll([0]));
		Assert.Empty(ByteLevenshtein.AllPairs([]));
		Assert.Empty(ByteLevenshtein.AllPairs([[0]]));
		Assert.Throws<ArgumentNullException>(() => new ByteLevenshtein(null!));
		Assert.Throws<ArgumentException>(() => ByteLevenshtein.AllPairs([null!]));
		Assert.Throws<ArgumentOutOfRangeException>(() => ByteLevenshtein.AllPairs(new byte[65537][]));
	}
}
