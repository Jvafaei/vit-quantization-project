"""Buffer batch-history text until an explicit boundary or 100 records."""

class BufferedHistoryWriter:
    def __init__(self, stream, flush_every=100):
        if type(flush_every) is not int or flush_every < 1:
            raise ValueError('flush_every must be a positive integer')
        self.stream=stream
        self.flush_every=flush_every
        self.pending=[]

    def write(self, text):
        if text:
            self.pending.append(text)
            if len(self.pending)>=self.flush_every:self.flush()
        return len(text)

    def flush(self):
        if self.pending:
            self.stream.write(''.join(self.pending))
            self.stream.flush()
            self.pending.clear()
        else:
            self.stream.flush()

    def close(self):
        if self.stream.closed:return
        try:self.flush()
        finally:self.stream.close()
