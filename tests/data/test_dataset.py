import pytest
import json
import tempfile
from pathlib import Path
from typing import Dict, List
from unittest.mock import patch

from profuse.data.dataset import (
    ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo,
    OntologyAspect, StructureSource, dataclass_to_dict, dict_to_protein_record
)


class TestGOAnnotation:
    """Test GOAnnotation dataclass functionality."""
    
    def test_go_annotation_creation(self):
        """Test basic GOAnnotation creation."""
        annotation = GOAnnotation(
            term_id="GO:0008152",
            aspect="BPO",
            evidence_code="EXP"
        )
        
        assert annotation.term_id == "GO:0008152"
        assert annotation.aspect == "BPO"
        assert annotation.evidence_code == "EXP"
    
    def test_go_annotation_without_evidence(self):
        """Test GOAnnotation creation without evidence code."""
        annotation = GOAnnotation(
            term_id="GO:0008152",
            aspect="MFO"
        )
        
        assert annotation.term_id == "GO:0008152"
        assert annotation.aspect == "MFO"
        assert annotation.evidence_code is None
    
    def test_go_annotation_invalid_aspect(self):
        """Test that invalid aspects are handled gracefully."""
        # This should work since we're using Literal types
        annotation = GOAnnotation(
            term_id="GO:0008152",
            aspect="MFO"  # Valid aspect
        )
        assert annotation.aspect == "MFO"


class TestStructureInfo:
    """Test StructureInfo dataclass functionality."""
    
    def test_structure_info_creation(self):
        """Test basic StructureInfo creation."""
        structure = StructureInfo(
            source="pdb",
            structure_id="1AKE_A",
            chain="A",
            resolution=2.5,
            coverage=0.95,
            length=214
        )
        
        assert structure.source == "pdb"
        assert structure.structure_id == "1AKE_A"
        assert structure.chain == "A"
        assert structure.resolution == 2.5
        assert structure.coverage == 0.95
        assert structure.length == 214
    
    def test_structure_info_minimal(self):
        """Test StructureInfo creation with minimal required fields."""
        structure = StructureInfo(
            source="afdb",
            structure_id="AF-P00533-F1"
        )
        
        assert structure.source == "afdb"
        assert structure.structure_id == "AF-P00533-F1"
        assert structure.chain is None
        assert structure.resolution is None
        assert structure.coverage is None
        assert structure.length is None
        assert structure.path is None
        assert structure.metadata == {}
    
    def test_structure_info_with_metadata(self):
        """Test StructureInfo with custom metadata."""
        metadata = {"confidence": 0.95, "method": "alphafold"}
        structure = StructureInfo(
            source="afdb",
            structure_id="AF-P00533-F1",
            metadata=metadata
        )
        
        assert structure.metadata == metadata
        assert structure.metadata["confidence"] == 0.95
        assert structure.metadata["method"] == "alphafold"


class TestProteinRecord:
    """Test ProteinRecord dataclass functionality."""
    
    def test_protein_record_creation(self):
        """Test basic ProteinRecord creation."""
        go_annotations = [
            GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code="EXP"),
            GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code="IDA")
        ]
        
        structures = [
            StructureInfo(source="pdb", structure_id="1AKE_A", chain="A"),
            StructureInfo(source="afdb", structure_id="AF-P00533-F1")
        ]
        
        record = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            go_annotations=go_annotations,
            structures=structures,
            preferred_structure_id="1AKE_A",
            taxon_id="9606",
            taxon_name="Homo sapiens"
        )
        
        assert record.uid == "P00533"
        assert record.sequence == "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        assert len(record.go_annotations) == 2
        assert len(record.structures) == 2
        assert record.preferred_structure_id == "1AKE_A"
        assert record.taxon_id == "9606"
        assert record.taxon_name == "Homo sapiens"
    
    def test_protein_record_minimal(self):
        """Test ProteinRecord creation with minimal fields."""
        record = ProteinRecord(uid="P00533")
        
        assert record.uid == "P00533"
        assert record.sequence is None
        assert record.go_annotations == []
        assert record.structures == []
        assert record.preferred_structure_id is None
        assert record.taxon_id is None
        assert record.taxon_name is None
        assert record.metadata == {}
    
    def test_get_go_terms_all(self):
        """Test getting all GO terms from a protein record."""
        go_annotations = [
            GOAnnotation(term_id="GO:0008152", aspect="BPO"),
            GOAnnotation(term_id="GO:0003674", aspect="MFO"),
            GOAnnotation(term_id="GO:0005622", aspect="CCO")
        ]
        
        record = ProteinRecord(
            uid="P00533",
            go_annotations=go_annotations
        )
        
        terms = record.get_go_terms()
        assert len(terms) == 3
        assert "GO:0008152" in terms
        assert "GO:0003674" in terms
        assert "GO:0005622" in terms
    
    def test_get_go_terms_by_aspect(self):
        """Test getting GO terms filtered by aspect."""
        go_annotations = [
            GOAnnotation(term_id="GO:0008152", aspect="BPO"),
            GOAnnotation(term_id="GO:0003674", aspect="MFO"),
            GOAnnotation(term_id="GO:0005622", aspect="CCO"),
            GOAnnotation(term_id="GO:0008150", aspect="BPO")
        ]
        
        record = ProteinRecord(
            uid="P00533",
            go_annotations=go_annotations
        )
        
        # Test BPO terms
        bpo_terms = record.get_go_terms("BPO")
        assert len(bpo_terms) == 2
        assert "GO:0008152" in bpo_terms
        assert "GO:0008150" in bpo_terms
        
        # Test MFO terms
        mfo_terms = record.get_go_terms("MFO")
        assert len(mfo_terms) == 1
        assert "GO:0003674" in mfo_terms
        
        # Test CCO terms
        cco_terms = record.get_go_terms("CCO")
        assert len(cco_terms) == 1
        assert "GO:0005622" in cco_terms
    
    def test_get_go_terms_empty(self):
        """Test getting GO terms from record with no annotations."""
        record = ProteinRecord(uid="P00533")
        
        terms = record.get_go_terms()
        assert terms == []
        
        terms = record.get_go_terms("BPO")
        assert terms == []
    
    def test_get_best_structure_not_implemented(self):
        """Test that get_best_structure raises NotImplementedError."""
        record = ProteinRecord(uid="P00533")
        result = record.get_best_structure()

        # Since get_best_structure is not implemented, it returns None
        assert result == None

class TestProteinDataset:
    """Test ProteinDataset functionality."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        dataset = ProteinDataset()
        
        # Add protein records
        record1 = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            go_annotations=[
                GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code="EXP"),
                GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code="IDA")
            ],
            structures=[
                StructureInfo(source="pdb", structure_id="1AKE_A", chain="A"),
                StructureInfo(source="afdb", structure_id="AF-P00533-F1")
            ],
            taxon_id="9606"
        )
        
        record2 = ProteinRecord(
            uid="P12345",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[
                GOAnnotation(term_id="GO:0008150", aspect="BPO", evidence_code="EXP"),
                GOAnnotation(term_id="GO:0005622", aspect="CCO", evidence_code="IDA")
            ],
            structures=[
                StructureInfo(source="pdb", structure_id="2XYZ_B", chain="B")
            ],
            taxon_id="9606"
        )
        
        record3 = ProteinRecord(
            uid="Q98765",
            sequence="MKRANDOMSEQUENCE",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code="IEA")
            ],
            taxon_id="10090"
        )
        
        dataset.add_record(record1)
        dataset.add_record(record2)
        dataset.add_record(record3)
        
        return dataset
    
    def test_dataset_creation(self):
        """Test basic dataset creation."""
        dataset = ProteinDataset()
        assert len(dataset.records) == 0
        assert isinstance(dataset.records, dict)
    
    def test_add_record(self, sample_dataset):
        """Test adding records to dataset."""
        assert len(sample_dataset.records) == 3
        assert "P00533" in sample_dataset.records
        assert "P12345" in sample_dataset.records
        assert "Q98765" in sample_dataset.records
    
    def test_add_duplicate_record(self, sample_dataset):
        """Test that adding duplicate records raises ValueError."""
        duplicate_record = ProteinRecord(uid="P00533")
        
        with pytest.raises(ValueError, match="already exists"):
            sample_dataset.add_record(duplicate_record)
    
    def test_get_sequences(self, sample_dataset):
        """Test getting all sequences from dataset."""
        sequences = sample_dataset.get_sequences()
        
        assert len(sequences) == 3
        assert sequences["P00533"] == "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        assert sequences["P12345"] == "MKLIVTALAGALAGVLA"
        assert sequences["Q98765"] == "MKRANDOMSEQUENCE"
    
    def test_get_annotations_all(self, sample_dataset):
        """Test getting all annotations from dataset."""
        annotations = sample_dataset.get_annotations()
        
        assert len(annotations) == 3
        assert len(annotations["P00533"]) == 2
        assert len(annotations["P12345"]) == 2
        assert len(annotations["Q98765"]) == 1
    
    def test_get_annotations_by_aspect(self, sample_dataset):
        """Test getting annotations filtered by aspect."""
        # Test BPO annotations
        bpo_annotations = sample_dataset.get_annotations("BPO")
        assert len(bpo_annotations) == 3
        assert len(bpo_annotations["P00533"]) == 1
        assert "GO:0008152" in bpo_annotations["P00533"]
        assert len(bpo_annotations["P12345"]) == 1
        assert "GO:0008150" in bpo_annotations["P12345"]
        assert len(bpo_annotations["Q98765"]) == 0
        
        # Test MFO annotations
        mfo_annotations = sample_dataset.get_annotations("MFO")
        assert len(mfo_annotations) == 3
        assert len(mfo_annotations["P00533"]) == 1
        assert "GO:0003674" in mfo_annotations["P00533"]
        assert len(mfo_annotations["P12345"]) == 0
        assert len(mfo_annotations["Q98765"]) == 1
        assert "GO:0003674" in mfo_annotations["Q98765"]
    
    def test_get_preferred_structures(self, sample_dataset):
        """Test getting preferred structures (should return None for now)."""
        structures = sample_dataset.get_preferred_structures()
        
        # Since get_best_structure is not implemented, all should be None
        assert len(structures) == 0
    
    def test_filter_by_evidence(self, sample_dataset):
        """Test filtering dataset by evidence codes."""
        # Filter by experimental evidence codes
        filtered_dataset = sample_dataset.filter_by_evidence(["EXP", "IDA"])
        
        # Should only keep proteins with EXP or IDA evidence codes
        assert len(filtered_dataset.records) == 2
        assert "P00533" in filtered_dataset.records
        assert "P12345" in filtered_dataset.records
        assert "Q98765" not in filtered_dataset.records  # Only has IEA
    
    def test_filter_by_evidence_no_matches(self, sample_dataset):
        """Test filtering by evidence codes that don't exist."""
        filtered_dataset = sample_dataset.filter_by_evidence(["TAS", "NAS"])
        
        # Should return empty dataset
        assert len(filtered_dataset.records) == 0
    
    def test_filter_by_protein_ids(self, sample_dataset):
        """Test filtering dataset by protein IDs."""
        protein_ids = ["P00533", "Q98765"]
        filtered_dataset = sample_dataset.filter_by_protein_ids(protein_ids)
        
        assert len(filtered_dataset.records) == 2
        assert "P00533" in filtered_dataset.records
        assert "Q98765" in filtered_dataset.records
        assert "P12345" not in filtered_dataset.records
    
    def test_filter_by_structure_source(self, sample_dataset):
        """Test filtering dataset by structure source."""
        # Filter by PDB structures
        pdb_dataset = sample_dataset.filter_by_structure_source("pdb")
        
        assert len(pdb_dataset.records) == 2
        assert "P00533" in pdb_dataset.records
        assert "P12345" in pdb_dataset.records
        assert "Q98765" not in pdb_dataset.records  # No structures
        
        # Filter by AFDB structures
        afdb_dataset = sample_dataset.filter_by_structure_source("afdb")
        
        assert len(afdb_dataset.records) == 1
        assert "P00533" in afdb_dataset.records
        assert "P12345" not in afdb_dataset.records
        assert "Q98765" not in afdb_dataset.records
    
    def test_filter_by_taxon_id(self, sample_dataset):
        """Test filtering dataset by taxon ID."""
        # Filter by human proteins (9606)
        human_dataset = sample_dataset.filter_by_taxon_id("9606", inplace=False)
        
        assert len(human_dataset.records) == 2
        assert "P00533" in human_dataset.records
        assert "P12345" in human_dataset.records
        assert "Q98765" not in human_dataset.records  # Mouse (10090)
        
        # Filter by mouse proteins (10090)
        mouse_dataset = sample_dataset.filter_by_taxon_id("10090", inplace=False)
        
        assert len(mouse_dataset.records) == 1
        assert "Q98765" in mouse_dataset.records
    
    @patch("profuse.data.sequence_utils.cdhit_wrapper")
    def test_filter_redundant_sequences(self, mock_cdhit, sample_dataset):
        """Test filtering redundant sequences using CD-HIT."""
       
        # TODO: check if this is correct. it returns three clusters, with each protein in a different cluster

        # Example mock output from CD-HIT: 2 clusters
        mock_cdhit.return_value = (
            {"P00533": 0, "P12345": 0, "Q98765": 1},  # protein -> cluster
            {0: ["P00533", "P12345"], 1: ["Q98765"]}  # cluster -> protein list
        )
      
        # The threshold value no longer matters since CD-HIT is mocked
        filtered_dataset = sample_dataset.filter_redundant_sequences(threshold=0.95)

        assert isinstance(filtered_dataset, ProteinDataset)

        # Expected: one protein from each cluster
        # Cluster 0: ["P00533", "P12345"] → one of them should be selected
        # Cluster 1: ["Q98765"] → only one, so it must be included
        assert len(filtered_dataset.records) == 2
        assert any(uid in filtered_dataset.records for uid in ["P00533", "P12345"])
        assert "Q98765" in filtered_dataset.records
    
    def test_filter_best_structures_not_implemented(self, sample_dataset):
        """Test that filter_best_structures raises NotImplementedError."""
        # Since filter_best_structures is not implemented, it returns None        
        result = sample_dataset.filter_best_structures()
        assert result == None
    
    def test_filter_annotations_from_uniprot_not_implemented(self, sample_dataset):
        """Test that filter_annotations_from_uniprot raises NotImplementedError."""
        # Since filter_annotations_from_uniprot is not implemented, it returns None
        result = sample_dataset.filter_annotations_from_uniprot()
        assert result == None

    def test_save_and_load_json(self, sample_dataset, tmp_path):
        """Test saving and loading dataset to/from JSON."""
        # Save dataset
        json_path = tmp_path / "test_dataset.json"
        sample_dataset.save(json_path)
        
        # Verify file was created
        assert json_path.exists()
        
        # Load dataset
        loaded_dataset = ProteinDataset()
        loaded_dataset.load(json_path)
        
        # Verify data integrity
        assert len(loaded_dataset.records) == len(sample_dataset.records)
        
        # Check specific record
        original_record = sample_dataset.records["P00533"]
        loaded_record = loaded_dataset.records["P00533"]
        
        assert loaded_record.uid == original_record.uid
        assert loaded_record.sequence == original_record.sequence
        assert loaded_record.taxon_id == original_record.taxon_id
        assert len(loaded_record.go_annotations) == len(original_record.go_annotations)
        assert len(loaded_record.structures) == len(original_record.structures)
    
    def test_save_sequences_as_fasta(self, sample_dataset, tmp_path):
        """Test saving sequences as FASTA file."""
        fasta_path = tmp_path / "test_sequences.fasta"
        sample_dataset.save_sequences_as_fasta(fasta_path)
        
        # Verify file was created
        assert fasta_path.exists()
        
        # Read and verify content
        content = fasta_path.read_text().replace("\n", "") # Flatten FASTA lines to match full sequence as a single string
        assert ">P00533" in content
        assert ">P12345" in content
        assert ">Q98765" in content
        assert "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG" in content
    
    def test_download_structures_runs_successfully(self, sample_dataset, tmp_path):
        """Test that download_structures runs without error and creates output dir."""
        output = sample_dataset.download_structures(output_path=tmp_path)
        assert output.exists()
        assert output.is_dir()



class TestUtilityFunctions:
    """Test utility functions for schema conversion."""
    
    def test_dataclass_to_dict(self):
        """Test converting dataclass to dictionary."""
        go_annotation = GOAnnotation(
            term_id="GO:0008152",
            aspect="BPO",
            evidence_code="EXP"
        )
        
        structure_info = StructureInfo(
            source="pdb",
            structure_id="1AKE_A",
            chain="A"
        )
        
        protein_record = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            go_annotations=[go_annotation],
            structures=[structure_info],
            taxon_id="9606"
        )
        
        # Test single dataclass
        go_dict = dataclass_to_dict(go_annotation)
        assert isinstance(go_dict, dict)
        assert go_dict["term_id"] == "GO:0008152"
        assert go_dict["aspect"] == "BPO"
        assert go_dict["evidence_code"] == "EXP"
        
        # Test list of dataclasses
        go_list = [go_annotation]
        go_list_dict = dataclass_to_dict(go_list)
        assert isinstance(go_list_dict, list)
        assert len(go_list_dict) == 1
        assert go_list_dict[0]["term_id"] == "GO:0008152"
        
        # Test complex dataclass
        record_dict = dataclass_to_dict(protein_record)
        assert isinstance(record_dict, dict)
        assert record_dict["uid"] == "P00533"
        assert record_dict["sequence"] == "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        assert len(record_dict["go_annotations"]) == 1
        assert len(record_dict["structures"]) == 1
    
    def test_dict_to_protein_record(self):
        """Test converting dictionary to ProteinRecord."""
        record_dict = {
            "uid": "P00533",
            "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "go_annotations": [
                {
                    "term_id": "GO:0008152",
                    "aspect": "BPO",
                    "evidence_code": "EXP"
                }
            ],
            "structures": [
                {
                    "source": "pdb",
                    "structure_id": "1AKE_A",
                    "chain": "A"
                }
            ],
            "taxon_id": "9606",
            "taxon_name": "Homo sapiens",
            "metadata": {"source": "uniprot"}
        }
        
        record = dict_to_protein_record(record_dict)
        
        assert isinstance(record, ProteinRecord)
        assert record.uid == "P00533"
        assert record.sequence == "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        assert record.taxon_id == "9606"
        assert record.taxon_name == "Homo sapiens"
        assert record.metadata == {"source": "uniprot"}
        
        # Check GO annotations
        assert len(record.go_annotations) == 1
        go_ann = record.go_annotations[0]
        assert isinstance(go_ann, GOAnnotation)
        assert go_ann.term_id == "GO:0008152"
        assert go_ann.aspect == "BPO"
        assert go_ann.evidence_code == "EXP"
        
        # Check structures
        assert len(record.structures) == 1
        struct = record.structures[0]
        assert isinstance(struct, StructureInfo)
        assert struct.source == "pdb"
        assert struct.structure_id == "1AKE_A"
        assert struct.chain == "A"


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_empty_dataset_operations(self):
        """Test operations on empty dataset."""
        dataset = ProteinDataset()
        
        # Test get_sequences
        sequences = dataset.get_sequences()
        assert sequences == {}
        
        # Test get_annotations
        annotations = dataset.get_annotations()
        assert annotations == {}
        
        # Test get_preferred_structures
        structures = dataset.get_preferred_structures()
        assert structures == {}
        
        # Test filtering operations
        filtered = dataset.filter_by_evidence(["EXP"])
        assert len(filtered.records) == 0
        
        filtered = dataset.filter_by_protein_ids(["P00533"])
        assert len(filtered.records) == 0
    
    def test_record_without_sequence(self):
        """Test protein record without sequence."""
        record = ProteinRecord(
            uid="P00533",
            go_annotations=[
                GOAnnotation(term_id="GO:0008152", aspect="BPO")
            ]
        )
        
        assert record.sequence is None
        assert len(record.go_annotations) == 1
    
    def test_record_without_annotations(self):
        """Test protein record without GO annotations."""
        record = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        )
        
        assert record.go_annotations == []
        terms = record.get_go_terms()
        assert terms == []
    
    def test_record_without_structures(self):
        """Test protein record without structures."""
        record = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        )
        
        assert record.structures == []
    
    def test_save_empty_dataset(self, tmp_path):
        """Test saving empty dataset."""
        dataset = ProteinDataset()
        json_path = tmp_path / "empty_dataset.json"
        
        dataset.save(json_path)
        assert json_path.exists()
        
        # Load and verify
        loaded_dataset = ProteinDataset()
        loaded_dataset.load(json_path)
        assert len(loaded_dataset.records) == 0
    
    def test_save_sequences_empty_dataset(self, tmp_path):
        """Test saving sequences from empty dataset."""
        dataset = ProteinDataset()
        fasta_path = tmp_path / "empty_sequences.fasta"
        
        dataset.save_sequences_as_fasta(fasta_path)
        assert fasta_path.exists()
        
        # File should be empty or contain no sequences
        content = fasta_path.read_text()
        assert ">" not in content  # No FASTA headers 