import csv
import io
import unittest
from vit_quantization.history_buffer import BufferedHistoryWriter

class RecordingStream(io.StringIO):
    def __init__(self):
        super().__init__();self.writes=0;self.flushes=0;self.final_text=None
    def write(self,text):self.writes+=1;return super().write(text)
    def flush(self):self.flushes+=1;return super().flush()
    def close(self):
        if not self.closed:self.final_text=self.getvalue()
        super().close()

class BufferedHistoryTests(unittest.TestCase):
    def test_csv_preserves_all_rows_and_flushes_at_boundaries(self):
        stream=RecordingStream();buffer=BufferedHistoryWriter(stream)
        writer=csv.DictWriter(buffer,fieldnames=['batch','loss'])
        writer.writeheader();buffer.flush()
        self.assertEqual(stream.writes,1)
        for batch in range(1,100):writer.writerow(dict(batch=batch,loss=batch/1000))
        self.assertEqual(stream.writes,1)
        writer.writerow(dict(batch=100,loss=.1))
        self.assertEqual(stream.writes,2)
        for batch in range(101,124):writer.writerow(dict(batch=batch,loss=batch/1000))
        buffer.flush()  # Epoch boundary.
        self.assertEqual(stream.writes,3)
        writer.writerow(dict(batch=124,loss=.124))
        buffer.close()
        self.assertTrue(stream.closed)
        rows=list(csv.DictReader(io.StringIO(stream.final_text)))
        self.assertEqual([int(row['batch']) for row in rows],list(range(1,125)))
        self.assertEqual([float(row['loss']) for row in rows],[batch/1000 for batch in range(1,125)])
        buffer.close()  # Cleanup remains idempotent.

    def test_cleanup_flushes_pending_jsonl_after_exception(self):
        stream=RecordingStream();buffer=BufferedHistoryWriter(stream)
        try:
            buffer.write('{"batch":1}\n')
            raise RuntimeError('interrupted epoch')
        except RuntimeError:
            pass
        finally:buffer.close()
        self.assertEqual(stream.final_text,'{"batch":1}\n')
