"""Replay actual per-text BGE response rows without inventing API receipts."""

import json
from contextlib import closing

import numpy as np

from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


class RealVectorReplay(LocalModelSession):
    def __init__(self, folder, **kwargs):
        super().__init__(folder, **kwargs)
        self.real_vectors = {}
        self.embedding_provenance = []
        self.duplicate_vector_max_abs_difference = 0.0
        with closing(self.db()) as db:
            rows = db.execute("SELECT id,receipt_sha256 FROM requests WHERE kind='embedding' AND state='success' ORDER BY id").fetchall()
        for key, digest in rows:
            receipt = self.folder / 'requests' / (key + '.json')
            if sha256(receipt) != digest:
                raise ValueError('Original embedding response hash differs')
            value = json.loads(receipt.read_text('utf-8'))
            body = value['request_json']
            if (value['endpoint'] != 'http://127.0.0.1:8779/v1/embeddings' or body.get('model') != 'bge-m3-fp16-local'
                    or content_hash([value['endpoint'], body]) != key):
                raise ValueError('Vector replay requires the exact original local BGE model and request identity')
            data = sorted(value['response_json']['data'], key=lambda row: row['index'])
            if len(data) != len(body['input']) or [r['index'] for r in data] != list(range(len(data))):
                raise ValueError('Original embedding response rows do not match their inputs')
            for text, row in zip(body['input'], data):
                vector = np.asarray(row['embedding'], dtype=np.float32)
                norm = np.linalg.norm(vector)
                if vector.shape != (1024,) or not np.isfinite(vector).all() or norm < 1e-8:
                    raise ValueError('Invalid original real vector')
                vector = vector / norm
                if text in self.real_vectors:
                    old = self.real_vectors[text][0]
                    self.duplicate_vector_max_abs_difference = max(self.duplicate_vector_max_abs_difference, float(np.max(np.abs(old - vector))))
                else:
                    self.real_vectors[text] = (vector, {'receipt_id': key, 'receipt_sha256': digest, 'response_row': row['index']})

    def embed_sync(self, texts):
        if not texts:
            raise ValueError('Nonempty exact embedding inputs required')
        values = []
        for text in texts:
            if text not in self.real_vectors:
                raise ValueError('No original actual BGE response row for embedding input ' + content_hash(text))
            vector, provenance = self.real_vectors[text]
            values.append(vector)
            self.embedding_provenance.append({'text_sha256': content_hash(text), **provenance})
        return np.asarray(values, dtype=np.float32)
