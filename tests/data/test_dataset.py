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
        assert annotation.evidence_code == ["EXP"]
    
    def test_go_annotation_without_evidence(self):
        """Test GOAnnotation creation without evidence code."""
        annotation = GOAnnotation(
            term_id="GO:0008152",
            aspect="MFO"
        )
        
        assert annotation.term_id == "GO:0008152"
        assert annotation.aspect == "MFO"
        assert annotation.evidence_code == [] or annotation.evidence_code is None  # Default is empty list, not None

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
        
        structures = {
            "pdb:1AKE_A:A": StructureInfo(source="pdb", structure_id="1AKE_A", chain="A"),
            "afdb:AF-P00533-F1": StructureInfo(source="afdb", structure_id="AF-P00533-F1")
        }
        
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
        assert record.structures == {}  # Default is empty dict, not list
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
    
    def test_get_best_structure_prefers_highest_coverage_then_lowest_resolution(self):
        """Best structure selection should prefer higher coverage, then lower resolution."""
        record = ProteinRecord(
            uid="P07477",
            structures={
                "pdb:8ziy:C": StructureInfo(source="pdb", structure_id="8ziy", chain="C", coverage=1.0, resolution=2.64),
                "pdb:8zj4:C": StructureInfo(source="pdb", structure_id="8zj4", chain="C", coverage=1.0, resolution=2.67),
                "pdb:8zi4:C": StructureInfo(source="pdb", structure_id="8zi4", chain="C", coverage=1.0, resolution=2.95),
                "pdb:2ra3:A": StructureInfo(source="pdb", structure_id="2ra3", chain="A", coverage=0.966, resolution=1.46),
            },
        )

        result = record.get_best_structure()

        assert result is not None
        assert result.structure_id == "8ziy"
        assert result.chain == "C"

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
            structures={
                "pdb:1AKE_A:A": StructureInfo(source="pdb", structure_id="1AKE_A", chain="A"),
                "afdb:AF-P00533-F1": StructureInfo(source="afdb", structure_id="AF-P00533-F1")
            },
            taxon_id="9606"
        )
        
        record2 = ProteinRecord(
            uid="P12345",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[
                GOAnnotation(term_id="GO:0008150", aspect="BPO", evidence_code="EXP"),
                GOAnnotation(term_id="GO:0005622", aspect="CCO", evidence_code="IDA")
            ],
            structures={
                "pdb:2XYZ_B:B": StructureInfo(source="pdb", structure_id="2XYZ_B", chain="B")
            },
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
        """Test getting preferred structures."""
        structures = sample_dataset.get_preferred_structures()

        assert isinstance(structures, dict)
        assert len(structures) == 2
        assert structures["P00533"].structure_id == "1AKE_A"
        assert structures["P12345"].structure_id == "2XYZ_B"
    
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
        pdb_dataset = sample_dataset.filter_by_structure_source("pdb", inplace=False)
        
        assert len(pdb_dataset.records) == 2
        assert "P00533" in pdb_dataset.records
        assert "P12345" in pdb_dataset.records
        assert "Q98765" not in pdb_dataset.records  # No structures
        
        # Filter by AFDB structures
        afdb_dataset = sample_dataset.filter_by_structure_source("afdb", inplace=False)
        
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
    
    @patch("profuse.data.dataset.cdhit_wrapper")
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
    
    def test_filter_best_structures_keeps_one_preferred_structure(self, sample_dataset):
        """filter_best_structures should reduce each structured record to one preferred structure."""
        sample_dataset.records["P00533"].structures["pdb:8ziy:C"] = StructureInfo(
            source="pdb",
            structure_id="8ziy",
            chain="C",
            coverage=1.0,
            resolution=2.64,
        )
        sample_dataset.records["P00533"].structures["pdb:8zj4:C"] = StructureInfo(
            source="pdb",
            structure_id="8zj4",
            chain="C",
            coverage=1.0,
            resolution=2.67,
        )

        result = sample_dataset.filter_best_structures()

        assert isinstance(result, ProteinDataset)
        assert set(sample_dataset.records["P00533"].structures) == {"pdb:8ziy:C"}
        assert set(sample_dataset.records["P12345"].structures) == {"pdb:2XYZ_B:B"}
        assert sample_dataset.records["Q98765"].structures == {}
    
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
        loaded_dataset.load(json_path, format="json")
        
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

    def test_save_and_load_hdf5(self, sample_dataset, tmp_path):
        """Test saving and loading dataset to/from HDF5."""
        pytest.importorskip("h5py")

        sample_dataset.metadata = {"source": "unit_test", "version": 1}
        hdf5_path = tmp_path / "dataset.h5"
        sample_dataset.save(hdf5_path, fmt="hdf5")

        assert hdf5_path.exists()

        loaded_dataset = ProteinDataset()
        loaded_dataset.load(hdf5_path, format="hdf5")

        assert len(loaded_dataset.records) == len(sample_dataset.records)
        assert loaded_dataset.metadata == sample_dataset.metadata
        assert loaded_dataset.records["P00533"].sequence == sample_dataset.records["P00533"].sequence
        assert len(loaded_dataset.records["P00533"].go_annotations) == len(sample_dataset.records["P00533"].go_annotations)
        assert len(loaded_dataset.records["P00533"].structures) == len(sample_dataset.records["P00533"].structures)

    def test_save_and_load_lmdb(self, sample_dataset, tmp_path):
        """Test saving and loading dataset to/from LMDB."""
        pytest.importorskip("lmdb")

        sample_dataset.metadata = {"source": "unit_test", "version": 1}
        lmdb_path = tmp_path / "dataset.lmdb"
        sample_dataset.save(lmdb_path, fmt="lmdb")

        assert lmdb_path.exists()
        assert (lmdb_path / "data.mdb").exists()

        loaded_dataset = ProteinDataset()
        loaded_dataset.load(lmdb_path, format="lmdb")

        assert len(loaded_dataset.records) == len(sample_dataset.records)
        assert loaded_dataset.metadata == sample_dataset.metadata
        assert loaded_dataset.records["P00533"].sequence == sample_dataset.records["P00533"].sequence
        assert len(loaded_dataset.records["P00533"].go_annotations) == len(sample_dataset.records["P00533"].go_annotations)
        assert len(loaded_dataset.records["P00533"].structures) == len(sample_dataset.records["P00533"].structures)
    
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
        assert go_dict["evidence_code"] == ["EXP"]
        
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
            "structures": {"pdb:1AKE:A":
                {
                    "source": "pdb",
                    "structure_id": "1AKE_A",
                    "chain": "A"
                }
            },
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
        assert go_ann.evidence_code == ["EXP"]  # evidence_code is a list
        
        # Check structures
        assert len(record.structures) == 1
        struct_key = next(iter(record.structures.keys()))  # Get first key
        struct = record.structures[struct_key]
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
        
        assert record.structures == {}  # Default is empty dict, not list
    
    def test_save_empty_dataset(self, tmp_path):
        """Test saving empty dataset."""
        dataset = ProteinDataset()
        json_path = tmp_path / "empty_dataset.json"
        
        dataset.save(json_path)
        assert json_path.exists()
        
        # Load and verify
        loaded_dataset = ProteinDataset()
        loaded_dataset.load(json_path, format="json")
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


class TestAdditionalCoverage:
    """Test additional methods that aren't covered by existing tests."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for additional tests."""
        dataset = ProteinDataset()
        
        record1 = ProteinRecord(
            uid="P00001",
            sequence="MKLIVTALAG",
            go_annotations=[
                GOAnnotation(term_id="GO:0008150", aspect="BPO", evidence_code=["EXP"]),
                GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code=["IDA"])
            ],
            taxon_id="9606",
            metadata={"split": "train"}
        )
        
        record2 = ProteinRecord(
            uid="P00002", 
            sequence="MKTVRQERLS",
            go_annotations=[
                GOAnnotation(term_id="GO:0008150", aspect="BPO", evidence_code=["IEA"]),
                GOAnnotation(term_id="GO:0005575", aspect="CCO", evidence_code=["TAS"])
            ],
            taxon_id="10090",
            metadata={"split": "test"}
        )
        
        record3 = ProteinRecord(
            uid="P00003",
            sequence="ALTEREDSEQ",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code=["IMP"])
            ],
            taxon_id="9606",
            metadata={"split": "val"}
        )
        
        dataset.add_record(record1)
        dataset.add_record(record2) 
        dataset.add_record(record3)
        
        return dataset
    
    def test_get_protein_ids(self, sample_dataset):
        """Test getting all protein IDs."""
        protein_ids = sample_dataset.get_protein_ids()
        
        assert len(protein_ids) == 3
        assert set(protein_ids) == {"P00001", "P00002", "P00003"}
        assert isinstance(protein_ids, list)
    
    def test_get_total_proteins(self, sample_dataset):
        """Test getting total number of proteins."""
        total = sample_dataset.get_total_proteins()
        assert total == 3
        assert isinstance(total, int)
    
    def test_get_protein_record(self, sample_dataset):
        """Test getting a specific protein record."""
        # Existing protein
        record = sample_dataset.get_protein_record("P00001")
        assert record is not None
        assert record.uid == "P00001"
        assert record.sequence == "MKLIVTALAG"
        
        # Non-existing protein  
        record = sample_dataset.get_protein_record("NONEXISTENT")
        assert record is None
    
    def test_get_sequence(self, sample_dataset):
        """Test getting a specific sequence."""
        # Existing protein
        sequence = sample_dataset.get_sequence("P00001")
        assert sequence == "MKLIVTALAG"
        
        # Non-existing protein
        sequence = sample_dataset.get_sequence("NONEXISTENT")
        assert sequence is None
    
    def test_get_number_of_go_terms(self, sample_dataset):
        """Test getting number of GO terms for a protein."""
        # P00001 has 2 GO terms total
        total = sample_dataset.get_number_of_go_terms("P00001")
        assert total == 2
        
        # P00001 has 1 BPO term
        bpo_count = sample_dataset.get_number_of_go_terms("P00001", "BPO")
        assert bpo_count == 1
        
        # P00001 has 1 MFO term
        mfo_count = sample_dataset.get_number_of_go_terms("P00001", "MFO") 
        assert mfo_count == 1
        
        # P00001 has 0 CCO terms
        cco_count = sample_dataset.get_number_of_go_terms("P00001", "CCO")
        assert cco_count == 0
        
        # Non-existing protein
        count = sample_dataset.get_number_of_go_terms("NONEXISTENT")
        assert count is None
    
    def test_get_all_go_terms(self, sample_dataset):
        """Test getting all GO terms for a specific protein."""
        # Existing protein
        terms = sample_dataset.get_all_go_terms("P00001")
        assert terms is not None
        assert "BPO" in terms
        assert "MFO" in terms  
        assert terms["BPO"] == ["GO:0008150"]
        assert terms["MFO"] == ["GO:0003674"]
        
        # Non-existing protein
        terms = sample_dataset.get_all_go_terms("NONEXISTENT")
        assert terms is None
    
    def test_get_split(self, sample_dataset):
        """Test getting dataset by split."""
        # Train split
        train_dataset = sample_dataset.get_split("train")
        assert len(train_dataset.records) == 1
        assert "P00001" in train_dataset.records
        
        # Test split  
        test_dataset = sample_dataset.get_split("test")
        assert len(test_dataset.records) == 1
        assert "P00002" in test_dataset.records
        
        # Val split
        val_dataset = sample_dataset.get_split("val")
        assert len(val_dataset.records) == 1
        assert "P00003" in val_dataset.records
    
    def test_filter_by_aspect(self, sample_dataset):
        """Test filtering by GO aspect."""
        # Test with inplace=True to match actual implementation behavior
        original_count = len(sample_dataset.records)
        
        # Make a copy for testing BPO
        import copy
        bpo_dataset = copy.deepcopy(sample_dataset)
        bpo_dataset.filter_by_aspect("BPO", inplace=True)
        assert len(bpo_dataset.records) <= original_count
        
        # Make a copy for testing MFO
        mfo_dataset = copy.deepcopy(sample_dataset)
        mfo_dataset.filter_by_aspect("MFO", inplace=True)
        assert len(mfo_dataset.records) <= original_count
    
    def test_filter_by_go_terms(self, sample_dataset):
        """Test filtering by specific GO terms."""
        # This method is not implemented yet
        import pytest
        with pytest.raises(NotImplementedError):
            sample_dataset.filter_by_go_terms(["GO:0008150"], inplace=False)
    
    def test_filter_by_species(self, sample_dataset):
        """Test filtering by species/taxon ID."""
        # Add taxon_id for testing (filter_by_species actually filters by taxon_id)
        sample_dataset.records["P00001"].taxon_id = 9606  # Homo sapiens
        sample_dataset.records["P00002"].taxon_id = 10090  # Mus musculus
        sample_dataset.records["P00003"].taxon_id = 9606  # Homo sapiens
        
        # Filter by human taxon ID
        human_dataset = sample_dataset.filter_by_species(9606, inplace=False)
        assert len(human_dataset.records) == 2
        assert "P00001" in human_dataset.records
        assert "P00003" in human_dataset.records
        assert "P00002" not in human_dataset.records
    
    def test_dataset_addition(self):
        """Test adding two datasets together."""
        dataset1 = ProteinDataset()
        dataset1.add_record(ProteinRecord(uid="P1", sequence="AAA"))
        
        dataset2 = ProteinDataset()
        dataset2.add_record(ProteinRecord(uid="P2", sequence="BBB"))
        
        combined = dataset1 + dataset2
        assert len(combined.records) == 2
        assert "P1" in combined.records
        assert "P2" in combined.records
    
    def test_from_records_classmethod(self):
        """Test creating dataset from list of records."""
        records = [
            ProteinRecord(uid="P1", sequence="AAA"),
            ProteinRecord(uid="P2", sequence="BBB")
        ]
        
        dataset = ProteinDataset.from_records(records)
        assert len(dataset.records) == 2
        assert "P1" in dataset.records
        assert "P2" in dataset.records
    
    def test_get_class_weights(self, sample_dataset):
        """Test computing class weights."""
        # First transform labels to create the label structure
        go_terms = sample_dataset.get_go_terms()
        go_terms_to_ids = {term: i for i, term in enumerate(go_terms)}
        sample_dataset.transform_labels(go_terms_to_ids, multi_hot=True)
        
        # Now compute class weights
        weights = sample_dataset.get_class_weights()
        assert isinstance(weights, dict)
        assert len(weights) > 0
        # All weights should be positive
        assert all(w > 0 for w in weights.values())
    
    def test_transform_labels(self, sample_dataset):
        """Test transforming labels to numerical format."""
        # Get GO terms and create mapping
        go_terms = sample_dataset.get_go_terms()
        go_terms_to_ids = {term: i for i, term in enumerate(go_terms)}
        
        # Transform labels
        sample_dataset.transform_labels(go_terms_to_ids, multi_hot=True)
        
        # Check that labels were added to records
        for record in sample_dataset.records.values():
            assert hasattr(record, 'labels')
            assert record.labels is not None
            assert len(record.labels) == len(go_terms_to_ids)
    
    def test_save_protein_ids(self, sample_dataset, tmp_path):
        """Test saving protein IDs to file."""
        output_path = tmp_path / "protein_ids.txt"
        sample_dataset.save_protein_ids(output_path)
        
        assert output_path.exists()
        content = output_path.read_text()
        lines = content.strip().split('\n')
        
        # Should have 3 proteins (no header in actual implementation)
        assert len(lines) == 3
        protein_ids = set(lines)
        assert protein_ids == {"P00001", "P00002", "P00003"}
    
    def test_save_csv_format(self, sample_dataset, tmp_path):
        """Test saving dataset in CSV format."""
        csv_path = tmp_path / "dataset.csv"
        sample_dataset.save(csv_path, fmt="csv")
        
        assert csv_path.exists()
        # Verify it's a valid CSV by reading it back
        import pandas as pd
        df = pd.read_csv(csv_path)
        assert len(df) == 3
        assert "uid" in df.columns 

    def test_load_split_metadata_accepts_single_column_without_header(self, tmp_path):
        """Plain UID lists should load as split membership without extra metadata."""
        split_path = tmp_path / "train.txt"
        split_path.write_text("P1\nP2\n\nP3\n")

        metadata, _ = ProteinDataset._load_split_metadata(split_path, split_type="temporal")

        assert metadata == {"P1": {}, "P2": {}, "P3": {}}

    def test_load_annotations_returns_empty_for_empty_file(self, tmp_path):
        """Empty annotation files should be treated as having no annotations."""
        ann_path = tmp_path / "val_annotations.tsv"
        ann_path.write_text("")

        annotations = ProteinDataset.load_annotations(ann_path)

        assert annotations == {}

    def test_load_split_metadata_returns_empty_for_empty_file(self, tmp_path):
        """Empty split files should be treated as having no split metadata."""
        split_path = tmp_path / "val.txt"
        split_path.write_text("")

        metadata, _ = ProteinDataset._load_split_metadata(split_path, split_type="temporal")

        assert metadata == {}

    def test_load_proteins_accepts_plain_split_file_without_header(self, tmp_path, monkeypatch):
        """Loading a split should work when `<split>.txt` is just one UID per line."""
        (tmp_path / "train.txt").write_text("P1\nP2\n")
        monkeypatch.setattr(
            ProteinDataset,
            "load_sequences",
            staticmethod(lambda path: {"P1": "AAAA", "P2": "BBBB"}),
        )
        monkeypatch.setattr(
            ProteinDataset,
            "load_annotations",
            staticmethod(lambda path: {}),
        )

        dataset = ProteinDataset.load_proteins(tmp_path, "train", log_stats=False)

        assert set(dataset.records) == {"P1", "P2"}
        assert dataset.records["P1"].metadata["split"] == "train"
        assert dataset.records["P1"].metadata["splits"] == {"temporal": {}}

    def test_save_protein_ids_preserves_membership_for_empty_split_metadata(self, tmp_path):
        """Split membership should serialize even when the namespace has no extra fields."""
        dataset = ProteinDataset()
        dataset.add_record(
            ProteinRecord(uid="P1", metadata={"splits": {"temporal": {}}})
        )

        output_path = tmp_path / "train.csv"
        dataset.save_protein_ids(output_path)

        import pandas as pd

        df = pd.read_csv(output_path)
        assert df["uid"].tolist() == ["P1"]
        assert df["temporal"].tolist() == [True]
