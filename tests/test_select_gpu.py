import unittest
from select_gpu import choose, memory_mb


def node(name, kind, used=0, state='MIXED', cpu=0, mem=0):
    return (f'NodeName={name} State={state} Gres=gpu:{kind}:2(S:0-1) '
            f'CPUTot=32 CPUAlloc={cpu} RealMemory=131072 AllocMem={mem} '
            f'AllocTRES=cpu={cpu},gres/gpu={used}')


class SelectionTests(unittest.TestCase):
    def choose(self, rows):
        return choose('\n'.join(rows), {'h', 'v', 'o'}, 1, 6, memory_mb('32G'))

    def test_preference_and_fallback(self):
        h = node('h', 'nvidia_h100_pcie')
        v = node('v', 'tesla_v100-pcie-32gb')
        o = node('o', 'tesla_v100-pcie-16gb')
        self.assertEqual(self.choose([o, v, h])[0][2], 'v')
        self.assertEqual(self.choose([o, h])[0][2], 'o')
        self.assertEqual(self.choose([node('o', 'tesla_v100-pcie-16gb', used=2), h])[0][2], 'h')
        self.assertEqual(self.choose([o, v, node('h', 'nvidia_h100_pcie', used=2)])[0][2], 'v')
        self.assertEqual(self.choose([o, node('v', 'tesla_v100-pcie-32gb', used=2),
                                     node('h', 'nvidia_h100_pcie', used=2)])[0][2], 'o')

    def test_unusable_nodes_and_resource_shortages(self):
        for fields in ({'state': 'DOWN'}, {'state': 'MIXED+DRAIN'},
                       {'cpu': 30}, {'mem': 120000}):
            choice, free = self.choose([node('v', 'tesla_v100-pcie-32gb', **fields),
                                        node('h', 'nvidia_h100_pcie')])
            self.assertEqual(choice[2], 'h')
            self.assertTrue(free)

    def test_busy_queue_and_partition_filter(self):
        choice, free = self.choose([node('h', 'nvidia_h100_pcie', used=2),
                                    node('v', 'tesla_v100-pcie-32gb', used=2)])
        self.assertEqual(choice[2], 'v')
        self.assertFalse(free)
        with self.assertRaises(ValueError):
            choose(node('x', 'nvidia_h100_pcie'), {'h'}, 1, 6, 1024)


if __name__ == '__main__':
    unittest.main()
