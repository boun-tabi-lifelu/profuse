
from profuse.models.encoders.base import BaseProteinEncoder
from profuse.models.schema.inputs import ProteinInput, BatchProteinInput
from profuse.models.schema.outputs import BatchProteinEmbeddingOutput
from profuse.models.architectures.cnn import MultiKernelCNN
from typing import Dict, Union

class DeepGOPlusEncoder(BaseProteinEncoder):
    def __init__(self, in_channels: int, 
                 nb_filters: int, max_kernel: int,  MAXLEN: int, initializer: str = None):
        super().__init__()
        self.cnn = MultiKernelCNN(
            in_channels=in_channels,
            nb_filters=nb_filters,
            max_kernel=max_kernel,
            MAXLEN=MAXLEN,
            initializer=initializer,
        )

    def forward(self, protein_input: Union[ProteinInput, BatchProteinInput], **kwargs) -> BatchProteinEmbeddingOutput:
        x = self.cnn(protein_input.features)
        return BatchProteinEmbeddingOutput(embeddings=x)
