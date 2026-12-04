import unittest
from types import SimpleNamespace
import torch
from vit_quantization.layerwise_data import ShardShuffleSampler

class Fixture:
    manifest={'shard_size':4}
    def __init__(self,count):self.count=count
    def __len__(self):return self.count

class ShardShuffleSamplerTests(unittest.TestCase):
    def test_all_samples_once_and_shards_are_contiguous(self):
        dataset=Fixture(19)
        sampler=ShardShuffleSampler(dataset,torch.Generator().manual_seed(7))
        first=list(sampler)
        self.assertEqual(sorted(first),list(range(19)))
        self.assertEqual(len(sampler),19)
        visited=[]
        for index in first:
            shard=index//4
            if not visited or shard!=visited[-1]:visited.append(shard)
        self.assertEqual(len(visited),5)
        self.assertNotEqual(visited,list(range(5)))
        self.assertTrue(any([i for i in first if i//4==shard]!=list(range(shard*4,min(shard*4+4,19))) for shard in visited))
        second=list(sampler)
        self.assertEqual(sorted(second),list(range(19)))
        self.assertNotEqual(first,second)

    def test_reproducible_with_seed_and_handles_prefix_limit(self):
        for count in (0,1,3,4,5,19):
            first=ShardShuffleSampler(Fixture(count),torch.Generator().manual_seed(31))
            second=ShardShuffleSampler(Fixture(count),torch.Generator().manual_seed(31))
            self.assertEqual(list(first),list(second))
            self.assertEqual(sorted(first),list(range(count)))
