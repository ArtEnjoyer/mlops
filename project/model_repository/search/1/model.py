import json

import faiss
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        config = json.loads(args["model_config"])
        self.index = faiss.read_index("/artifacts/index.faiss")
        dimension = pb_utils.get_input_config_by_name(config, "EMBEDDING")["dims"][0]
        self.k = pb_utils.get_output_config_by_name(config, "NEIGHBOR_IDS")["dims"][0]
        if self.index.d != dimension or self.index.ntotal < self.k:
            raise ValueError(f"Incompatible index: d={self.index.d}, ntotal={self.index.ntotal}")
        if self.index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("The search model requires an inner-product index")
        pb_utils.Logger.log_info(f"Loaded FAISS index: {self.index.ntotal} vectors, d={dimension}")

    def execute(self, requests):
        responses = []
        for request in requests:
            vector = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            if not np.isfinite(vector).all() or not np.any(vector):
                error = pb_utils.TritonError("EMBEDDING must be finite and nonzero",
                                             pb_utils.TritonError.INVALID_ARG)
                responses.append(pb_utils.InferenceResponse(error=error))
                continue
            _, ids = self.index.search(vector.reshape(1, -1), self.k)
            output = pb_utils.Tensor("NEIGHBOR_IDS", ids[0])
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses
