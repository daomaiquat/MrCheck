"""Read unquantized FastText v12 word/subword vectors without loading all weights.

Format and signed-byte FNV hashing follow the upstream fastText source:
https://github.com/facebookresearch/fastText/tree/main/src
Only dense unpruned unsupervised models are supported. The output matrix is
unneeded for inference. This keeps cc.vi.300 usable on an 8 GB CPU machine.
"""
import mmap
from pathlib import Path
import struct


def subword_hash(data):
    value = 2166136261
    for byte in data:
        value = ((value ^ ((byte if byte < 128 else byte - 256) & 0xffffffff)) * 16777619) & 0xffffffff
    return value


class FastTextMmap:
    def __init__(self, path):
        import numpy as np
        self._file = Path(path).open("rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        data = self._map
        magic, version = struct.unpack_from("<ii", data, 0)
        if magic != 793712314 or version != 12:
            self.close()
            raise ValueError("Only FastText v12 binaries are supported")
        args = struct.unpack_from("<12id", data, 8)
        self.dimension, self.bucket, self.minn, self.maxn = args[0], args[8], args[9], args[10]
        if args[7] not in (1, 2):
            self.close()
            raise ValueError("Expected an unsupervised FastText model")
        offset = 8 + struct.calcsize("<12id")
        size, self.nwords, nlabels, ntokens, pruned = struct.unpack_from("<iiiqq", data, offset)
        if pruned != -1 or nlabels != 0 or not (0 < size == self.nwords):
            self.close()
            raise ValueError("Pruned or labelled models are unsupported")
        offset += struct.calcsize("<iiiqq")
        self.dictionary = {}
        for index in range(size):
            end = data.find(b"\0", offset)
            if end < 0:
                self.close()
                raise ValueError("Truncated dictionary")
            self.dictionary[data[offset:end]] = index
            offset = end + 1 + 8 + 1  # null terminator, int64 count, int8 entry type
        quantized = data[offset]
        offset += 1
        rows, columns = struct.unpack_from("<qq", data, offset)
        offset += 16
        if quantized or columns != self.dimension or rows != self.nwords + self.bucket:
            self.close()
            raise ValueError("Expected dense input matrix with nwords + bucket rows")
        if offset + rows * columns * 4 > len(data):
            self.close()
            raise ValueError("Truncated input matrix")
        self.matrix = np.ndarray((rows, columns), dtype="<f4", buffer=data, offset=offset)
        self.cache = {}

    def close(self):
        self.matrix = None
        if getattr(self, "_map", None) is not None:
            self._map.close()
        if getattr(self, "_file", None) is not None:
            self._file.close()

    def get_word_vector(self, word):
        import numpy as np
        if word in self.cache:
            return self.cache[word]
        wid = self.dictionary.get(word.encode("utf-8"))
        ids = [] if wid is None else [wid]
        if word != "</s>" and self.maxn > 0:
            bounded = "<" + word + ">"
            for start in range(len(bounded)):
                for length in range(max(1, self.minn), self.maxn + 1):
                    end = start + length
                    if end > len(bounded):
                        break
                    if length == 1 and (start == 0 or end == len(bounded)):
                        continue
                    ids.append(self.nwords + subword_hash(bounded[start:end].encode("utf-8")) % self.bucket)
        vector = np.zeros(self.dimension, dtype=np.float32)
        for index in ids:  # Preserve upstream accumulation order and float32 rounding.
            vector += self.matrix[index]
        if ids:
            vector *= 1.0 / len(ids)
        self.cache[word] = vector
        return vector

    def get_dimension(self):
        return self.dimension
