import pytest
import pandas as pd
import tempfile
from pathlib import Path
from io import StringIO

from profuse.data.io import cafa, pdbch, blastknn
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo
from profuse.data.io.loader_registry import get_loader


class TestCAFA5IO:
    """Test CAFA5 format I/O functionality."""
    
    @pytest.fixture
    def sample_cafa5_data(self):
        """Sample CAFA5 data for testing."""
        return [
            ["A0A009IHW8", "GO:0008152", "BPO"],
            ["A0A009IHW8", "GO:0016799", "MFO"],
            ["X6RM59", "GO:0005622", "CCO"],
            ["P00533", "GO:0003674", "MFO"],
            ["P00533", "GO:0008150", "BPO"]
        ]
    
    @pytest.fixture
    def sample_cafa5_file(self, tmp_path, sample_cafa5_data):
        """Create a sample CAFA5 directory structure for testing."""
        # Create directory structure
        train_dir = tmp_path / "Train"
        train_dir.mkdir()
        
        # Create train_sequences.fasta
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            f.write(">A0A009IHW8\nMKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG\n")
            f.write(">X6RM59\nMKLLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
            f.write(">P00533\nMKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
        
        # Create train_terms.tsv
        terms_file = train_dir / "train_terms.tsv"
        with open(terms_file, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
            for row in sample_cafa5_data:
                f.write(f"{row[0]}\t{row[1]}\t{row[2]}\n")
        
        # Create train_taxonomy.tsv
        taxonomy_file = train_dir / "train_taxonomy.tsv"
        with open(taxonomy_file, 'w', newline='') as f:
            f.write("EntryID\ttaxonomyID\n")
            f.write("A0A009IHW8\t9606\n")
            f.write("X6RM59\t9606\n")
            f.write("P00533\t9606\n")
        
        return tmp_path
    
    def test_load_cafa5_success(self, sample_cafa5_file):
        """Test successful CAFA5 loading."""
        dataset = cafa.load_cafa5(str(sample_cafa5_file))
        assert isinstance(dataset, ProteinDataset) 
        assert len(dataset.records) == 3  # 3 unique proteins
        
        # Check specific proteins
        assert "A0A009IHW8" in dataset.records
        assert "X6RM59" in dataset.records
        assert "P00533" in dataset.records
        
        # Check A0A009IHW8 annotations
        record1 = dataset.records["A0A009IHW8"]
        assert len(record1.go_annotations) == 2
        go_terms = [ann.term_id for ann in record1.go_annotations]
        assert "GO:0008152" in go_terms
        assert "GO:0016799" in go_terms
        assert record1.sequence == "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        
        # Check P00533 annotations
        record2 = dataset.records["P00533"]
        assert len(record2.go_annotations) == 2
        go_terms = [ann.term_id for ann in record2.go_annotations]
        assert "GO:0003674" in go_terms
        assert "GO:0008150" in go_terms
    
    def test_load_cafa5_with_header(self, tmp_path):
        """Test CAFA5 loading with header row."""
        # Create directory structure
        train_dir = tmp_path / "Train"
        train_dir.mkdir()
        
        # Create train_sequences.fasta
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            f.write(">P00533\nMKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
        
        # Create train_terms.tsv
        terms_file = train_dir / "train_terms.tsv"
        with open(terms_file, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("P00533\tGO:0008150\tBPO\n")
        
        # Create train_taxonomy.tsv
        taxonomy_file = train_dir / "train_taxonomy.tsv"
        with open(taxonomy_file, 'w', newline='') as f:
            f.write("EntryID\ttaxonomyID\n")
            f.write("P00533\t9606\n")
        
        dataset = cafa.load_cafa5(str(tmp_path))
        
        assert len(dataset.records) == 1
        assert "P00533" in dataset.records
        assert len(dataset.records["P00533"].go_annotations) == 2

    @pytest.mark.parametrize(
        ("loader", "aspect_value", "taxonomy_contents"),
        [
            (
                cafa.load_cafa5,
                "MFO",
                "EntryID\ttaxonomyID\nP00533\t9606\n",
            ),
            (
                cafa.load_cafa6,
                "F",
                "P00533\t9606\n",
            ),
        ],
    )
    def test_load_cafa_family_test_targets_annotated_vs_superset(
        self,
        tmp_path,
        loader,
        aspect_value,
        taxonomy_contents,
    ):
        """CAFA5/6 should support annotated-only or full inference-superset test targets."""
        train_dir = tmp_path / "Train"
        train_dir.mkdir()
        test_dir = tmp_path / "Test (Targets)"
        test_dir.mkdir()

        with open(train_dir / "train_sequences.fasta", "w") as f:
            f.write(">P00533\nMKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")

        with open(train_dir / "train_terms.tsv", "w", newline="") as f:
            f.write("EntryID\tterm\taspect\n")
            f.write(f"P00533\tGO:0003674\t{aspect_value}\n")

        with open(train_dir / "train_taxonomy.tsv", "w", newline="") as f:
            f.write(taxonomy_contents)

        with open(test_dir / "testsuperset.fasta", "w") as f:
            f.write(">T00001\nMTESTSEQONE\n")
            f.write(">T00002\nMTESTSEQTWO\n")

        annotated_only = loader(str(tmp_path), test_targets="annotated")
        superset = loader(str(tmp_path), test_targets="superset")

        assert set(annotated_only.records) == {"P00533"}
        assert set(superset.records) == {"P00533", "T00001", "T00002"}
        assert superset.records["T00001"].metadata["split"] == "test"
        assert superset.records["T00002"].metadata["split"] == "test"
        assert annotated_only.metadata["test_targets"] == "annotated"
        assert superset.metadata["test_targets"] == "superset"

    def test_load_cafa5_empty_file(self, tmp_path):
        """Test CAFA5 loading with empty file."""
        # Create directory structure
        train_dir = tmp_path / "Train"
        train_dir.mkdir()
        
        # Create empty train_sequences.fasta
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            pass  # Empty file
        
        # Create train_terms.tsv with only header
        terms_file = train_dir / "train_terms.tsv"
        with open(terms_file, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
        
        # Create train_taxonomy.tsv
        taxonomy_file = train_dir / "train_taxonomy.tsv"
        with open(taxonomy_file, 'w', newline='') as f:
            f.write("EntryID\ttaxonomyID\n")
        
        # Create empty fasta file
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            pass  # Empty file

        dataset = cafa.load_cafa5(str(tmp_path))

        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 0
    
    def test_load_cafa5_invalid_rows(self, tmp_path):
        """Test CAFA5 loading with invalid rows (should be skipped)."""
        # Create directory structure
        train_dir = tmp_path / "Train"
        train_dir.mkdir()
        
        # Create train_sequences.fasta
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            f.write(">P00533\nMKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
        
        # Create train_terms.tsv with invalid rows
        terms_file = train_dir / "train_terms.tsv"
        with open(terms_file, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("P00533\n")  # Incomplete row
            f.write("P00533\tGO:0008150\n")  # Missing aspect
            f.write("P00533\tGO:0005622\tCCO\n")
        
        # Create train_taxonomy.tsv
        taxonomy_file = train_dir / "train_taxonomy.tsv"
        with open(taxonomy_file, 'w', newline='') as f:
            f.write("EntryID\ttaxonomyID\n")
            f.write("P00533\t9606\n")
        
        dataset = cafa.load_cafa5(str(tmp_path))
        
        assert len(dataset.records) == 1
        assert "P00533" in dataset.records
        # Should only have the valid annotations
        assert len(dataset.records["P00533"].go_annotations) == 2
    
    def test_write_cafa5_success(self, tmp_path):
        """Test successful CAFA5 writing."""
        # Create a dataset
        dataset = ProteinDataset()
        
        record1 = ProteinRecord(
            uid="P00533",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO"),
                GOAnnotation(term_id="GO:0008150", aspect="BPO")
            ]
        )
        
        record2 = ProteinRecord(
            uid="A0A009IHW8",
            go_annotations=[
                GOAnnotation(term_id="GO:0005622", aspect="CCO")
            ]
        )
        
        dataset.add_record(record1)
        dataset.add_record(record2)
        
        # Write to file
        output_path = tmp_path / "output_cafa5.tsv"
        cafa.write_cafa5(dataset, str(output_path))
        
        # Verify file was created
        assert output_path.exists()
        
        # Read and verify content
        df = pd.read_csv(output_path, sep='\t')
        assert len(df) == 3  # 3 annotations total
        assert list(df.columns) == ["EntryID", "term", "aspect"]
        
        # Check specific entries
        p00533_entries = df[df["EntryID"] == "P00533"]
        assert len(p00533_entries) == 2
        
        a0a009ihw8_entries = df[df["EntryID"] == "A0A009IHW8"]
        assert len(a0a009ihw8_entries) == 1
    
    def test_write_cafa5_empty_dataset(self, tmp_path):
        """Test CAFA5 writing with empty dataset."""
        dataset = ProteinDataset()
        
        output_path = tmp_path / "empty_output_cafa5.tsv"
        cafa.write_cafa5(dataset, str(output_path))
        
        assert output_path.exists()
        
        # Should only contain header
        with open(output_path, 'r') as f:
            lines = f.readlines()
            assert len(lines) == 1
            assert lines[0].strip() == "EntryID\tterm\taspect"
    
    def test_write_cafa5_without_annotations(self, tmp_path):
        """Test CAFA5 writing with proteins that have no annotations."""
        dataset = ProteinDataset()
        
        record = ProteinRecord(uid="P00533")
        dataset.add_record(record)
        
        output_path = tmp_path / "no_annotations_cafa5.tsv"
        cafa.write_cafa5(dataset, str(output_path))
        
        assert output_path.exists()
        
        # Should only contain header
        with open(output_path, 'r') as f:
            lines = f.readlines()
            assert len(lines) == 1
            assert lines[0].strip() == "EntryID\tterm\taspect"
    


class TestCAFA6IO:
    """CAFA6 Kaggle layout: Test/ instead of Test (Targets)/, ground truth in Test/test_terms.tsv."""

    @pytest.fixture
    def cafa6_root(self, tmp_path):
        train_dir = tmp_path / "Train"
        train_dir.mkdir()
        (train_dir / "train_sequences.fasta").write_text(
            ">sp|P00001|A_HUMAN Train protein OX=9606\nMKTRAIN\n"
            ">sp|P00003|C_HUMAN PK protein OX=9606\nMKPARTIAL\n"
        )
        (train_dir / "train_terms.tsv").write_text(
            "EntryID\tterm\taspect\nP00001\tGO:0003674\tF\nP00003\tGO:0005575\tC\n"
        )
        (train_dir / "train_taxonomy.tsv").write_text("P00001\t9606\nP00003\t9606\n")

        test_dir = tmp_path / "Test"
        test_dir.mkdir()
        (test_dir / "testsuperset.fasta").write_text(
            ">N00001\tNK protein\nMKNOKNOW\n"
            ">P00003\tPK protein\nMKPARTIAL\n"
            ">X00004\tunannotated\nMKNONE\n"
        )
        (test_dir / "test_terms.tsv").write_text(
            "EntryID\tterm\taspect\nN00001\tGO:0003824\tF\nP00003\tGO:0005737\tC\n"
        )
        return tmp_path

    @staticmethod
    def _test_records(dataset):
        return {r.uid: r for r in dataset.records.values() if r.metadata["split"] == "test"}

    def test_annotated_test_split_from_test_dir(self, cafa6_root):
        dataset = cafa.load_cafa6(str(cafa6_root))

        test = self._test_records(dataset)
        assert set(test) == {"N00001", "P00003"}
        assert [(a.term_id, a.aspect) for a in test["N00001"].go_annotations] == [("GO:0003824", "MFO")]
        assert [(a.term_id, a.aspect) for a in test["P00003"].go_annotations] == [("GO:0005737", "CCO")]

    def test_superset_keeps_unannotated_targets(self, cafa6_root):
        superset = cafa.load_cafa6(str(cafa6_root), test_targets="superset")
        assert set(self._test_records(superset)) == {"N00001", "P00003", "X00004"}


class TestPDBCHIO:
    """Test PDBCH format I/O functionality."""

    @pytest.fixture(autouse=True)
    def disable_structure_downloads(self, monkeypatch):
        """Avoid real structure downloads during tests."""
        def _no_download(self, *args, **kwargs):
            return None

        monkeypatch.setattr(ProteinDataset, "download_structures", _no_download)

    @pytest.fixture
    def sample_pdbch_content(self):
        """Sample PDBCH content for testing.

        NOTE: PDB-chain column uses hyphen (e.g. 1ABC-A),
        and load_pdbch will convert to uid '1abc_A'.
        """
        return """### GO-terms (molecular_function)
GO:0003674\tGO:0003824\tGO:0005488
### GO-names (molecular_function)
molecular_function\tmolecular_function\tmolecular_function
### GO-terms (biological_process)
GO:0008150\tGO:0009987\tGO:0019538
### GO-names (biological_process)
biological_process\tbiological_process\tbiological_process
### GO-terms (cellular_component)
GO:0005575\tGO:0005622\tGO:0005737
### GO-names (cellular_component)
cellular_component\tcellular_component\tcellular_component
### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)
1ABC-A\tGO:0003674,GO:0003824\tGO:0008150\tGO:0005575,GO:0005622
2XYZ-B\tGO:0005488\tGO:0009987,GO:0019538\tGO:0005737
3DEF-C\t\t\t"""

    @pytest.fixture
    def sample_pdbch_dir(self, tmp_path, sample_pdbch_content):
        """Create a sample PDBCH directory structure for testing."""
        data_dir = tmp_path / "pdbch_data"
        data_dir.mkdir()

        # annotations
        (data_dir / "nrPDB-GO_annot.tsv").write_text(sample_pdbch_content)

        # split files – note: IDs with hyphen, loader will map to '1abc_A' etc.
        (data_dir / "nrPDB-GO_train.txt").write_text("1ABC-A\n2XYZ-B\n")
        (data_dir / "nrPDB-GO_valid.txt").write_text("3DEF-C\n")
        (data_dir / "nrPDB-GO_test.txt").write_text("")

        # Create mock PDB files for loader
        pdb_dir = data_dir / "pdb"
        pdb_dir.mkdir()
        (pdb_dir / "1ABC-A_0.pdb").touch()
        (pdb_dir / "2XYZ-B_1.pdb").touch()
        (pdb_dir / "3DEF-C_2.pdb").touch()

        return data_dir

    def test_load_pdbch_success(self, sample_pdbch_dir):
        """Test successful PDBCH loading."""
        dataset = pdbch.load_pdbch(str(sample_pdbch_dir))

        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 3  # 3 proteins

        # IDs are normalized to lowercase PDB + '_' + chain
        assert "1abc_A" in dataset.records
        assert "2xyz_B" in dataset.records
        assert "3def_C" in dataset.records

        # Check 1abc-A_0 annotations
        record1 = dataset.records["1abc_A"]
        assert len(record1.go_annotations) == 5  # 2 MFO + 1 BPO + 2 CCO
        go_terms = {ann.term_id for ann in record1.go_annotations}
        assert {"GO:0003674", "GO:0003824", "GO:0008150", "GO:0005575", "GO:0005622"} <= go_terms
        assert record1.metadata["split"] == "train"

        # Check 2xyz-B_1 annotations
        record2 = dataset.records["2xyz_B"]
        assert len(record2.go_annotations) == 4  # 1 MFO + 2 BPO + 1 CCO
        go_terms = {ann.term_id for ann in record2.go_annotations}
        assert {"GO:0005488", "GO:0009987", "GO:0019538", "GO:0005737"} <= go_terms
        assert record2.metadata["split"] == "train"

        # Check 3def-C_2 (no annotations)
        record3 = dataset.records["3def_C"]
        assert len(record3.go_annotations) == 0
        assert record3.metadata["split"] == "val"

    def test_load_pdbch_empty_file(self, tmp_path):
        """Test PDBCH loading with empty annotation file."""
        data_dir = tmp_path / "empty_pdbch"
        data_dir.mkdir()

        # Empty annotations
        (data_dir / "nrPDB-GO_annot.tsv").write_text("")

        # Empty split files
        (data_dir / "nrPDB-GO_train.txt").write_text("")
        (data_dir / "nrPDB-GO_valid.txt").write_text("")
        (data_dir / "nrPDB-GO_test.txt").write_text("")

        dataset = pdbch.load_pdbch(str(data_dir))

        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 0

    def test_load_pdbch_only_headers(self, tmp_path):
        """Test PDBCH loading with only header sections and no data rows."""
        data_dir = tmp_path / "headers_only_pdbch"
        data_dir.mkdir()

        (data_dir / "nrPDB-GO_annot.tsv").write_text(
            "### GO-terms (molecular_function)\n"
            "GO:0003674\tGO:0003824\n"
            "### GO-names (molecular_function)\n"
            "molecular_function\tmolecular_function\n"
            "### GO-terms (biological_process)\n"
            "GO:0008150\n"
            "### GO-names (biological_process)\n"
            "biological_process\n"
            "### GO-terms (cellular_component)\n"
            "GO:0005575\n"
            "### GO-names (cellular_component)\n"
            "cellular_component\n"
            "### PDB-chain\tGO-terms (molecular_function)\t"
            "GO-terms (biological_process)\tGO-terms (cellular_component)\n"
        )

        (data_dir / "nrPDB-GO_train.txt").write_text("")
        (data_dir / "nrPDB-GO_valid.txt").write_text("")
        (data_dir / "nrPDB-GO_test.txt").write_text("")

        dataset = pdbch.load_pdbch(str(data_dir))

        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 0

    def test_load_pdbch_missing_sections(self, tmp_path):
        """Test PDBCH loading when some GO header sections are missing."""
        data_dir = tmp_path / "missing_sections_pdbch"
        data_dir.mkdir()

        (data_dir / "nrPDB-GO_annot.tsv").write_text(
            "### GO-terms (molecular_function)\n"
            "GO:0003674\n"
            "### PDB-chain\tGO-terms (molecular_function)\t"
            "GO-terms (biological_process)\tGO-terms (cellular_component)\n"
            "1ABC-A\tGO:0003674\t\t\n"
        )

        (data_dir / "nrPDB-GO_train.txt").write_text("1ABC-A\n")
        (data_dir / "nrPDB-GO_valid.txt").write_text("")
        (data_dir / "nrPDB-GO_test.txt").write_text("")

        pdb_dir = data_dir / "pdb"
        pdb_dir.mkdir()
        (pdb_dir / "1ABC-A_0.pdb").touch()

        dataset = pdbch.load_pdbch(str(data_dir))

        assert len(dataset.records) == 1
        print(dataset.records)
        assert "1abc_A" in dataset.records
        rec = dataset.records["1abc_A"]
        assert len(rec.go_annotations) == 1
        assert rec.go_annotations[0].term_id == "GO:0003674"
        assert rec.go_annotations[0].aspect == "MFO"

    def test_write_pdbch_success(self, tmp_path):
        """Test successful PDBCH writing."""
        dataset = ProteinDataset()

        record1 = ProteinRecord(
            uid="1abc_A",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO"),
                GOAnnotation(term_id="GO:0008150", aspect="BPO"),
                GOAnnotation(term_id="GO:0005575", aspect="CCO"),
            ],
            metadata={"split": "train"},
        )

        record2 = ProteinRecord(
            uid="2xyz_B",
            go_annotations=[
                GOAnnotation(term_id="GO:0003824", aspect="MFO"),
                GOAnnotation(term_id="GO:0009987", aspect="BPO"),
            ],
            metadata={"split": "val"},
        )

        dataset.add_record(record1)
        dataset.add_record(record2)

        output_path = tmp_path / "output_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(output_path))

        assert output_path.exists()
        content = output_path.read_text()

        # Headers
        assert "### GO-terms (molecular_function)" in content
        assert "### GO-terms (biological_process)" in content
        assert "### GO-terms (cellular_component)" in content
        assert "### PDB-chain" in content

        # GO terms
        for term in ["GO:0003674", "GO:0003824", "GO:0008150", "GO:0009987", "GO:0005575"]:
            assert term in content

        # Protein IDs as written
        assert "1abc_A" in content
        assert "2xyz_B" in content

    def test_write_pdbch_empty_dataset(self, tmp_path):
        """Test PDBCH writing with empty dataset (only headers)."""
        dataset = ProteinDataset()

        output_path = tmp_path / "empty_output_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(output_path))

        assert output_path.exists()
        content = output_path.read_text()

        # Header blocks must exist
        assert "### GO-terms (molecular_function)" in content
        assert "### GO-terms (biological_process)" in content
        assert "### GO-terms (cellular_component)" in content
        assert "### PDB-chain" in content

        # No data lines (non-header, non-empty)
        lines = content.splitlines()
        data_lines = [line for line in lines if line and not line.startswith("###")]
        assert len(data_lines) == 0

    def test_write_pdbch_without_annotations(self, tmp_path):
        """Test PDBCH writing with proteins that have no annotations."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="1abc_A", metadata={"split": "train"})
        dataset.add_record(record)

        output_path = tmp_path / "no_annotations_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(output_path))

        assert output_path.exists()
        content = output_path.read_text()

        # Headers present
        assert "### GO-terms (molecular_function)" in content
        assert "### GO-terms (biological_process)" in content
        assert "### GO-terms (cellular_component)" in content
        assert "### PDB-chain" in content

        # Protein appears, but no GO terms necessarily
        assert "1abc_A" in content

    def test_pdbch_roundtrip_load_and_write(self, tmp_path, sample_pdbch_dir):
        """Sanity check: load then write produces a file with consistent structure."""
        dataset = pdbch.load_pdbch(str(sample_pdbch_dir))

        out_path = tmp_path / "roundtrip_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(out_path))

        assert out_path.exists()
        content = out_path.read_text()

        # Basic structural checks
        assert "### GO-terms (molecular_function)" in content
        assert "### GO-terms (biological_process)" in content
        assert "### GO-terms (cellular_component)" in content
        assert "### PDB-chain" in content

        # All loaded uids should appear as written
        for uid in dataset.records:
            assert uid in content


class TestBlastKNNIO:
    """Test BlastKNN format I/O functionality."""
    
    @pytest.fixture
    def sample_blastknn_data(self):
        """Sample BlastKNN data for testing."""
        return {
            "sequences": {
                "A0A009IHW8": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                "X6RM59": "MKLLILVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEQGKVVLLTFLTQTI",
                "P00533": "MKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEQGKVVLLTFLTQTI"
            },
            "annotations": {
                "C": {  # CCO annotations
                    "A0A009IHW8": ["GO:0005737", "GO:0016020"],
                    "X6RM59": ["GO:0005622"],
                    "P00533": ["GO:0005886"]
                },
                "F": {  # MFO annotations  
                    "A0A009IHW8": ["GO:0016799", "GO:0003824"],
                    "X6RM59": ["GO:0005515"],
                    "P00533": ["GO:0003674", "GO:0004672"]
                },
                "P": {  # BPO annotations
                    "A0A009IHW8": ["GO:0008152"],
                    "X6RM59": ["GO:0006810", "GO:0015031"],
                    "P00533": ["GO:0008150", "GO:0007165"]
                }
            }
        }
    
    @pytest.fixture
    def sample_blastknn_training_dir(self, tmp_path, sample_blastknn_data):
        """Create a sample BlastKNN training directory structure for testing."""
        data_dir = tmp_path / "blastknn_data"
        data_dir.mkdir()
        
        # Create training FASTA file
        training_fasta = data_dir / "uniprot_sprot_exp.fasta"
        with open(training_fasta, 'w') as f:
            for uid, seq in sample_blastknn_data["sequences"].items():
                f.write(f">{uid}\n{seq}\n")
        
        # Create annotation files for each aspect
        for aspect_code, aspect_name in [("C", "CCO"), ("F", "MFO"), ("P", "BPO")]:
            annotation_file = data_dir / f"uniprot_sprot_exp.{aspect_code}.is_a"
            with open(annotation_file, 'w') as f:
                for uid, go_terms in sample_blastknn_data["annotations"][aspect_code].items():
                    go_terms_str = ",".join(go_terms)
                    f.write(f"{uid}\t{go_terms_str}\n")
        
        return data_dir
    
    @pytest.fixture
    def sample_blastknn_validation_dir(self, tmp_path, sample_blastknn_data):
        """Create a sample BlastKNN validation directory structure for testing."""
        data_dir = tmp_path / "blastknn_data"
        data_dir.mkdir()
        
        # Create validation FASTA file (subset of training data)
        validation_fasta = data_dir / "validate.fasta"
        with open(validation_fasta, 'w') as f:
            # Only include first 2 proteins for validation
            for uid in ["A0A009IHW8", "X6RM59"]:
                seq = sample_blastknn_data["sequences"][uid]
                f.write(f">{uid}\n{seq}\n")
        
        # Create validation annotation files for each aspect
        for aspect_code, aspect_name in [("C", "CCO"), ("F", "MFO"), ("P", "BPO")]:
            annotation_file = data_dir / f"validate.{aspect_code}.is_a"
            with open(annotation_file, 'w') as f:
                for uid in ["A0A009IHW8", "X6RM59"]:
                    if uid in sample_blastknn_data["annotations"][aspect_code]:
                        go_terms = sample_blastknn_data["annotations"][aspect_code][uid]
                        go_terms_str = ",".join(go_terms)
                        f.write(f"{uid}\t{go_terms_str}\n")
        
        return data_dir
    
    @pytest.fixture
    def sample_blastknn_full_dir(self, tmp_path, sample_blastknn_data):
        """Create a complete BlastKNN directory with both training and validation data."""
        data_dir = tmp_path / "blastknn_data"
        data_dir.mkdir()
        
        # Create training FASTA file
        training_fasta = data_dir / "uniprot_sprot_exp.fasta"
        with open(training_fasta, 'w') as f:
            for uid, seq in sample_blastknn_data["sequences"].items():
                f.write(f">{uid}\n{seq}\n")
        
        # Create validation FASTA file
        validation_fasta = data_dir / "validate.fasta"
        with open(validation_fasta, 'w') as f:
            # Only include first 2 proteins for validation
            for uid in ["A0A009IHW8", "X6RM59"]:
                seq = sample_blastknn_data["sequences"][uid]
                f.write(f">{uid}\n{seq}\n")
        
        # Create training annotation files
        for aspect_code, aspect_name in [("C", "CCO"), ("F", "MFO"), ("P", "BPO")]:
            annotation_file = data_dir / f"uniprot_sprot_exp.{aspect_code}.is_a"
            with open(annotation_file, 'w') as f:
                for uid, go_terms in sample_blastknn_data["annotations"][aspect_code].items():
                    go_terms_str = ",".join(go_terms)
                    f.write(f"{uid}\t{go_terms_str}\n")
        
        # Create validation annotation files
        for aspect_code, aspect_name in [("C", "CCO"), ("F", "MFO"), ("P", "BPO")]:
            annotation_file = data_dir / f"validate.{aspect_code}.is_a"
            with open(annotation_file, 'w') as f:
                for uid in ["A0A009IHW8", "X6RM59"]:
                    if uid in sample_blastknn_data["annotations"][aspect_code]:
                        go_terms = sample_blastknn_data["annotations"][aspect_code][uid]
                        go_terms_str = ",".join(go_terms)
                        f.write(f"{uid}\t{go_terms_str}\n")
        
        return data_dir
    
    def test_load_blastknn_fasta(self, sample_blastknn_training_dir, sample_blastknn_data):
        """Test loading FASTA sequences from BlastKNN format."""
        fasta_path = sample_blastknn_training_dir / "uniprot_sprot_exp.fasta"
        sequences = blastknn.load_blastknn_fasta(fasta_path)
        
        assert len(sequences) == 3
        assert "A0A009IHW8" in sequences
        assert "X6RM59" in sequences
        assert "P00533" in sequences
        
        # Check specific sequences
        assert sequences["A0A009IHW8"] == sample_blastknn_data["sequences"]["A0A009IHW8"]
        assert sequences["X6RM59"] == sample_blastknn_data["sequences"]["X6RM59"]
        assert sequences["P00533"] == sample_blastknn_data["sequences"]["P00533"]
    
    def test_load_blastknn_annotations(self, sample_blastknn_training_dir, sample_blastknn_data):
        """Test loading annotations from BlastKNN .is_a format."""
        # Test CCO annotations
        cco_path = sample_blastknn_training_dir / "uniprot_sprot_exp.C.is_a"
        cco_annotations = blastknn.load_blastknn_annotations(cco_path, "CCO")
        
        assert len(cco_annotations) == 3
        assert "A0A009IHW8" in cco_annotations
        assert len(cco_annotations["A0A009IHW8"]) == 2
        
        # Check annotation objects
        cco_terms = {ann.term_id for ann in cco_annotations["A0A009IHW8"]}
        assert "GO:0005737" in cco_terms
        assert "GO:0016020" in cco_terms
        
        # Check aspects are set correctly
        for ann in cco_annotations["A0A009IHW8"]:
            assert ann.aspect == "CCO"
    
    def test_load_blastknn_training_success(self, sample_blastknn_training_dir):
        """Test successful BlastKNN training dataset loading."""
        dataset = blastknn.load_blastknn_training(sample_blastknn_training_dir)
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 3
        
        # Check specific proteins exist
        assert "A0A009IHW8" in dataset.records
        assert "X6RM59" in dataset.records
        assert "P00533" in dataset.records
        
        # Check A0A009IHW8 has annotations from all aspects
        record = dataset.records["A0A009IHW8"]
        assert len(record.go_annotations) == 5  # 2 CCO + 2 MFO + 1 BPO
        
        # Check all aspects are represented
        aspects = {ann.aspect for ann in record.go_annotations}
        assert "CCO" in aspects
        assert "MFO" in aspects
        assert "BPO" in aspects
        
        # Check specific terms
        terms = {ann.term_id for ann in record.go_annotations}
        assert "GO:0005737" in terms  # CCO
        assert "GO:0016799" in terms  # MFO
        assert "GO:0008152" in terms  # BPO
    
    def test_load_blastknn_validation_success(self, sample_blastknn_validation_dir):
        """Test successful BlastKNN validation dataset loading."""
        dataset = blastknn.load_blastknn_validation(sample_blastknn_validation_dir)
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 2  # Only A0A009IHW8 and X6RM59
        
        # Check specific proteins exist
        assert "A0A009IHW8" in dataset.records
        assert "X6RM59" in dataset.records
        assert "P00533" not in dataset.records  # Not in validation set
    
    def test_load_blastknn_split_training(self, sample_blastknn_full_dir):
        """Test loading BlastKNN with training split."""
        dataset = blastknn.load_blastknn(sample_blastknn_full_dir, split="train")
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 3  # All training proteins
        assert "A0A009IHW8" in dataset.records
        assert "X6RM59" in dataset.records
        assert "P00533" in dataset.records
    
    def test_load_blastknn_split_validation(self, sample_blastknn_full_dir):
        """Test loading BlastKNN with validation split."""
        dataset = blastknn.load_blastknn(sample_blastknn_full_dir, split="val")
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 2  # Only validation proteins
        assert "A0A009IHW8" in dataset.records
        assert "X6RM59" in dataset.records
        assert "P00533" not in dataset.records
    
    def test_load_blastknn_split_both(self, sample_blastknn_full_dir):
        """Test loading BlastKNN with both splits combined."""
        dataset = blastknn.load_blastknn(sample_blastknn_full_dir, split="both")
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 5  # (train:3 val: 2 records with duplicates)
        assert "A0A009IHW8" in dataset.records
        assert "X6RM59" in dataset.records
        assert "P00533" in dataset.records
    
    def test_load_blastknn_invalid_split(self, sample_blastknn_full_dir):
        """Test loading BlastKNN with invalid split parameter."""
        with pytest.raises(ValueError, match="Invalid split"):
            blastknn.load_blastknn(sample_blastknn_full_dir, split="invalid")
    
    def test_load_blastknn_duplicate_removal(self, tmp_path, sample_blastknn_data):
        """Test that duplicate annotations are properly removed."""
        data_dir = tmp_path / "blastknn_data"
        data_dir.mkdir()
        
        # Create FASTA file
        training_fasta = data_dir / "uniprot_sprot_exp.fasta"
        with open(training_fasta, 'w') as f:
            f.write(">TEST_PROTEIN\nMKTVRQERLKSIVRILERSKEP\n")
        
        # Create annotation files with intentional duplicates
        # CCO file with GO:0005737
        cco_file = data_dir / "uniprot_sprot_exp.C.is_a"
        with open(cco_file, 'w') as f:
            f.write("TEST_PROTEIN\tGO:0005737\n")
        
        # MFO file with the same GO:0005737 (wrong aspect, but testing duplicate removal)
        mfo_file = data_dir / "uniprot_sprot_exp.F.is_a"
        with open(mfo_file, 'w') as f:
            f.write("TEST_PROTEIN\tGO:0005737,GO:0003824\n")
        
        # BPO file
        bpo_file = data_dir / "uniprot_sprot_exp.P.is_a"
        with open(bpo_file, 'w') as f:
            f.write("TEST_PROTEIN\tGO:0008152\n")
        
        dataset = blastknn.load_blastknn_training(data_dir)
        record = dataset.records["TEST_PROTEIN"]
        
        # Should have 4 unique annotations: (GO:0005737, CCO), (GO:0005737, MFO), (GO:0003824, MFO), (GO:0008152, BPO)
        # Different aspects make them unique: (GO:0005737, CCO) != (GO:0005737, MFO)
        assert len(record.go_annotations) == 4
        
        # Check that we have the expected terms
        annotations = {(ann.term_id, ann.aspect) for ann in record.go_annotations}
        expected = {("GO:0005737", "CCO"), ("GO:0005737", "MFO"), ("GO:0003824", "MFO"), ("GO:0008152", "BPO")}
        # Should have all 4 unique combinations
        assert annotations == expected
    
    def test_load_blastknn_empty_annotations(self, tmp_path):
        """Test loading BlastKNN with empty annotation files."""
        data_dir = tmp_path / "blastknn_data"
        data_dir.mkdir()
        
        # Create FASTA file
        training_fasta = data_dir / "uniprot_sprot_exp.fasta"
        with open(training_fasta, 'w') as f:
            f.write(">TEST_PROTEIN\nMKTVRQERLKSIVRILERSKEP\n")
        
        # Create empty annotation files
        for aspect_code in ["C", "F", "P"]:
            annotation_file = data_dir / f"uniprot_sprot_exp.{aspect_code}.is_a"
            with open(annotation_file, 'w') as f:
                pass  # Empty file
        
        dataset = blastknn.load_blastknn_training(data_dir)
        
        assert len(dataset.records) == 1
        record = dataset.records["TEST_PROTEIN"]
        assert len(record.go_annotations) == 0
        assert record.sequence == "MKTVRQERLKSIVRILERSKEP"
    
    def test_load_blastknn_malformed_annotation_lines(self, tmp_path, caplog):
        """Test handling of malformed annotation lines."""
        data_dir = tmp_path / "blastknn_data"
        data_dir.mkdir()
        
        # Create FASTA file
        training_fasta = data_dir / "uniprot_sprot_exp.fasta"
        with open(training_fasta, 'w') as f:
            f.write(">TEST_PROTEIN\nMKTVRQERLKSIVRILERSKEP\n")
        
        # Create annotation file with malformed lines
        cco_file = data_dir / "uniprot_sprot_exp.C.is_a"
        with open(cco_file, 'w') as f:
            f.write("TEST_PROTEIN\tGO:0005737\n")  # Valid line
            f.write("MALFORMED_LINE_NO_TAB\n")     # Invalid line
            f.write("TOO\tMANY\tTABS\tHERE\n")   # Invalid line
            f.write("TEST_PROTEIN\tGO:0016020\n")  # Valid line
        
        # Create empty files for other aspects
        for aspect_code in ["F", "P"]:
            annotation_file = data_dir / f"uniprot_sprot_exp.{aspect_code}.is_a"
            with open(annotation_file, 'w') as f:
                pass
        
        dataset = blastknn.load_blastknn_training(data_dir)
        
        # Should have 1 protein with 2 valid annotations
        assert len(dataset.records) == 1
        record = dataset.records["TEST_PROTEIN"]
        assert len(record.go_annotations) == 2
        
        # Check that warnings were logged for malformed lines
        assert "Skipping malformed line" in caplog.text
    
    def test_load_blastknn_file_not_found(self, tmp_path):
        """Test BlastKNN loading with missing files."""
        data_dir = tmp_path / "blastknn_data"
        data_dir.mkdir()
        
        # Test missing FASTA file
        with pytest.raises(FileNotFoundError, match="FASTA file not found"):
            blastknn.load_blastknn_training(data_dir)
        
        # Test missing annotation file
        training_fasta = data_dir / "uniprot_sprot_exp.fasta"
        with open(training_fasta, 'w') as f:
            f.write(">TEST_PROTEIN\nMKTVRQERLKSIVRILERSKEP\n")
        
        with pytest.raises(FileNotFoundError, match="Annotation file not found"):
            blastknn.load_blastknn_training(data_dir)
    
    def test_load_blastknn_directory_not_found(self):
        """Test BlastKNN loading with non-existent directory."""
        with pytest.raises(FileNotFoundError, match="BlastKNN data directory not found"):
            blastknn.load_blastknn("nonexistent_directory")
    
    def test_load_blastknn_real_data_sample(self, tmp_path):
        """Test BlastKNN loader with a sample of real data format and content."""
        data_dir = tmp_path / "blastknn_real_sample"
        data_dir.mkdir()
        
        # Create validation FASTA with real sequences from the attachment
        validation_fasta = data_dir / "validate.fasta"
        with open(validation_fasta, 'w') as f:
            f.write(">A0A024B7W1\n")
            f.write("MKNPKKKSGGFRIVNMLKRGVARVSPFGGLKRLPAGLLLGHGPIRMVLAILAFLRFTAIKPSLGLINRWGSVGKKEAMEIIKKFKKDLAAMLRIINARKEKKRRGADTSVGIVGLLLTTAMAAEVTRRGSAYYMYLDRNDAGEAISFPTTLGMNKCYIQIMDLGHMCDATMSYECPMLDEGVEPDDVDCWCNTTSTWVVYGTCHHKKGEARRSRRAVTLPSHSTRKLQTRSQTWLESREYTKHLIRVENWIFRNPGFALAAAAIAWLLGSSTSQKVIYLVMILLIAPAYSIRCIGVSNRDFVEGMSGGTWVDVVLEHGGCVTVMAQDKPTVDIELVTTTVSNMAEVRSYCYEASISDMASDSRCPTQGEAYLDKQSDTQYVCKRTLVDRGWGNGCGLFGKGSLVTCAKFACSKKMTGKSIQPENLEYRIMLSVHGSQHSGMIVNDTGHETDENRAKVEITPNSPRAEATLGGFGSLGLDCEPRTGLDFSDLYYLTMNNKHWLVHKEWFHDIPLPWHAGADTGTPHWNNKEALVEFKDAHAKRQTVVVLGSQEGAVHTALAGALEAEMDGAKGRLSSGHLKCRLKMDKLRLKGVSYSLCTAAFTFTKIPAETLHGTVTVEVQYAGTDGPCKVPAQMAVDMQTLTPVGRLITANPVITESTENSKMMLELDPPFGDSYIVIGVGEKKITHHWHRSGSTIGKAFEATVRGAKRMAVLGDTAWDFGSVGGALNSLGKGIHQIFGAAFKSLFGGMSWFSQILIGTLLMWLGLNTKNGSISLMCLALGGVLIFLSTAVSADVGCSVDFSKKETRCGTGVFVYNDVEAWRDRYKYHPDSPRRLAAAVKQAWEDGICGISSVSRMENIMWRSVEGELNAILEENGVQLTVVVGSVKNPMWRGPQRLPVPVNELPHGWKAWGKSYFVRAAKTNNSFVVDGDTLKECPLKHRAWNSFLVEDHGFGVFHTSVWLKVREDYSLECDPAVIGTAVKGKEAVHSDLGYWIESEKNDTWRLKRAHLIEMKTCEWPKSHTLWTDGIEESDLIIPKSLAGPLSHHNTREGYRTQMKGPWHSEELEIRFEECPGTKVHVEETCGTRGPSLRSTTASGRVIEEWCCRECTMPPLSFRAKDGCWYGMEIRPRKEPESNLVRSMVTAGSTDHMDHFSLGVLVILLMVQEGLKKRMTTKIIISTSMAVLVAMILGGFSMSDLAKLAILMGATFAEMNTGGDVAHLALIAAFKVRPALLVSFIFRANWTPRESMLLALASCLLQTAISALEGDLMVLINGFALAWLAIRAMVVPRTDNITLAILAALTPLARGTLLVAWRAGLATCGGFMLLSLKGKGSVKKNLPFVMALGLTAVRLVDPINVVGLLLLTRSGKRSWPPSEVLTAVGLICALAGGFAKADIEMAGPMAAVGLLIVSYVVSGKSVDMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLVEDDGPPMREIILKVVLMTICGMNPIAIPFAAGAWYVYVKTGKRSGALWDVPAPKEVKKGETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGSALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAWDGHSEVQLLAVPPGERARNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGRREEETPVECFEPSMLKKKQLTVLDLHPGAGKTRRVLPEIVREAIKTRLRTVILAPTRVVAAEMEEALRGLPVRYMTTAVNVTHSGTEIVDLMCHATFTSRLLQPIRVPNYNLYIMDEAHFTDPSSIAARGYISTRVEMGEAAAIFMTATPPGTRDAFPDSNSPIMDTEVEVPERAWSSGFDWVTDHSGKTVWFVPSVRNGNEIAACLTKAGKRVIQLSRKTFETEFQKTKHQEWDFVVTTDISEMGANFKADRVIDSRRCLKPVILDGERVILAGPMPVTHASAAQRRGRIGRNPNKPGDEYLYGGGCAETDEDHAHWLEARMLLDNIYLQDGLIASLYRPEADKVAAIEGEFKLRTEQRKTFVELMKRGDLPVWLAYQVASAGITYTDRRWCFDGTTNNTIMEDSVPAEVWTRHGEKRVLKPRWMDARVCSDHAALKSFKEFAAGKRGAAFGVMEALGTLPGHMTERFQEAIDNLAVLMRAETGSRPYKAAAAQLPETLETIMLLGLLGTVSLGIFFVLMRNKGIGKMGFGMVTLGASAWLMWLSEIEPARIACVLIVVFLLLVVLIPEPEKQRSPQDNQMAIIIMVAVGLLGLITANELGWLERTKSDLSHLMGRREEGATIGFSMDIDLRPASAWAIYAALTTFITPAVQHAVTTSYNNYSLMAMATQAGVLFGMGKGMPFYAWDFGVPLLMIGCYSQLTPLTLIVAIILLVAHYMYLIPGLQAAAARAAQKRTAAGIMKNPVVDGIVVTDIDTMTIDPQVEKKMGQVLLIAVAVSSAILSRTAWGWGEAGALITAATSTLWEGSPNKYWNSSTATSLCNIFRGSYLAGASLIYTVTRNAGLVKRRGGGTGETLGEKWKARLNQMSALEFYSYKKSGITEVCREEARRALKDGVATGGHAVSRGSAKLRWLVERGYLQPYGKVIDLGCGRGGWSYYAATIRKVQEVKGYTKGGPGHEEPMLVQSYGWNIVRLKSGVDVFHMAAEPCDTLLCDIGESSSSPEVEEARTLRVLSMVGDWLEKRPGAFCIKVLCPYTSTMMETLERLQRRYGGGLVRVPLSRNSTHEMYWVSGAKSNTIKSVSTTSQLLLGRMDGPRRPVKYEEDVNLGSGTRAVVSCAEAPNMKIIGNRIERIRSEHAETWFFDENHPYRTWAYHGSYEAPTQGSASSLINGVVRLLSKPWDVVTGVTGIAMTDTTPYGQQRVFKEKVDTRVPDPQEGTRQVMSMVSSWLWKELGKHKRPRVCTKEEFINKVRSNAALGAIFEEEKEWKTAVEAVNDPRFWALVDKEREHHLRGECQSCVYNMMGKREKKQGEFGKAKGSRAIWYMWLGARFLEFEALGFLNEDHWMGRENSGGGVEGLGLQRLGYVLEEMSRIPGGRMYADDTAGWDTRISRFDLENEALITNQMEKGHRALALAIIKYTYQNKVVKVLRPAEKGKTVMDIISRQDQRGSGQVVTYALNTFTNLVVQLIRNMEAEEVLEMQDLWLLRRSEKVTNWLQSNGWDRLKRMAVSGDDCVVKPIDDRFAHALRFLNDMGKVRKDTQEWKPSTGWDNWEEVPFCSHHFNKLHLKDGRSIVVPCRHQDELIGRARVSPGAGWSIRETACLAKSYAQMWQLLYFHRRDLRLMANAICSSVPVDWVPTGRTTWSIHGKGEWMTTEDMLVVWNRVWIEENDHMEDKTPVTKWTDIPYLGKREDLWCGSLIGHRPRTTWAENIKNTVNMVRRIIGDEEKYMDYLSTQVRYLGEEGSTPGVL\n")
            f.write(">A0A024QYV7\n")
            f.write("MAEGDNRSTNLLAAETASLEEQLQGWGEVMLMADKVLRWERAWFPPAIMGVVSLVFLIIYYLDPSVLSGVSCFVMFLCLADYLVPILAPRIFGSNKWTTEQQQRFHEICSNLVKTRRRAVGWWKRLFTLKEEKPKMYFMTMIVSLAAVAWVGQQVHNLLLTYLIVTSLLLLPGLNQHGIILKYIGMAKREINKLLKQKEKKNE\n")
            f.write(">A0A024QZE7\n")
            f.write("MPRSGAPKERPAEPLTPPPSYGHQPQTGSGESSGASGDKDHLYSTVCKPRSPKPAAPAAPPFSSSSGVLGTGLCELDRLLQELNATQFNITDEIMSQFPSSKVASGEQKEDQSEDKKRPSLPSSPSPGLPKASATSATLELDRLMASLSDFRVQNHLPASGPTQPPVVSSTNEGSPSPPEPTGKGSLDTMLGLLQSDLSRRGVPTQAKGLCGSCNKPIAGQVVTALGRAWHPEHFVCGGCSTALGGSSFFEKDGAPFCPECYFERFSPRCGFCNQPIRHKMVTALGTHWHPEHFCCVSCGEPFGDEGFHEREGRPYCRRDFLQLFAPRCQGCQGPILDNYISALSALWHPDCFVCRECFAPFSGGSFFEHEGRPLCENHFHARRGSLCATCGLPVTGRCVSALGRRFHPDHFTCTFCLRPLTKGSFQERAGKPYCQPCFLKLFG\n")
        
        # Create annotation files with real data format (using actual patterns from real files)
        # CCO annotations - real format from validate.C.is_a
        cco_file = data_dir / "validate.C.is_a"
        with open(cco_file, 'w') as f:
            # Real annotation from actual file
            f.write("A0A024B7W1\tGO:0005575,GO:0005622,GO:0005813,GO:0005815,GO:0005856,GO:0015630,GO:0043226,GO:0043228,GO:0043229,GO:0043232,GO:0110165\n")
            f.write("A0A024QYV7\tGO:0005575,GO:0005622,GO:0005737,GO:0005783,GO:0012505,GO:0043226,GO:0043227,GO:0043229,GO:0043231,GO:0110165\n")
            f.write("A0A024QZE7\tGO:0005575,GO:0005622,GO:0005737,GO:0005829,GO:0005925,GO:0030054,GO:0030055,GO:0043226,GO:0043227,GO:0043229,GO:0043231,GO:0070161,GO:0110165\n")
        
        # Create empty MFO and BPO files (these proteins don't have annotations in these aspects in real data)
        mfo_file = data_dir / "validate.F.is_a"
        with open(mfo_file, 'w') as f:
            pass  # Empty - these proteins don't have MFO annotations in real data
        
        bpo_file = data_dir / "validate.P.is_a"
        with open(bpo_file, 'w') as f:
            pass  # Empty - these proteins don't have BPO annotations in real data
        
        # Test the loader
        dataset = blastknn.load_blastknn_validation(data_dir)
        
        # Verify dataset structure
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 3
        
        # Check protein IDs
        assert "A0A024B7W1" in dataset.records
        assert "A0A024QYV7" in dataset.records  
        assert "A0A024QZE7" in dataset.records
        
        # Check A0A024B7W1 sequence matches real data
        record_b7w1 = dataset.records["A0A024B7W1"]
        expected_seq_start = "MKNPKKKSGGFRIVNMLKRGVARVSPFGGLKRLPAGLLLGHGPIRMVLAILAFLRFTAIKPSLGLINRWGSVGKKEAMEIIKKFKKDLAAMLRIINARKEKKRR"
        assert record_b7w1.sequence.startswith(expected_seq_start)
        assert len(record_b7w1.sequence) == 3423  # Actual sequence length from the provided data
        
        # Check A0A024B7W1 has the expected CCO annotations from real data
        assert len(record_b7w1.go_annotations) == 11  # All CCO annotations
        cco_terms = {ann.term_id for ann in record_b7w1.go_annotations}
        expected_cco_terms = {
            "GO:0005575", "GO:0005622", "GO:0005813", "GO:0005815", "GO:0005856", 
            "GO:0015630", "GO:0043226", "GO:0043228", "GO:0043229", "GO:0043232", "GO:0110165"
        }
        assert cco_terms == expected_cco_terms
        
        # Check all annotations are CCO aspect
        for ann in record_b7w1.go_annotations:
            assert ann.aspect == "CCO"
        
        # Check A0A024QYV7 sequence and annotations
        record_qyv7 = dataset.records["A0A024QYV7"]
        expected_seq_qyv7 = "MAEGDNRSTNLLAAETASLEEQLQGWGEVMLMADKVLRWERAWFPPAIMGVVSLVFLIIYYLDPSVLSGVSCFVMFLCLADYLVPILAPRIFGSNKWTTEQQQRFHEICSNLVKTRRRAVGWWKRLFTLKEEKPKMYFMTMIVSLAAVAWVGQQVHNLLLTYLIVTSLLLLPGLNQHGIILKYIGMAKREINKLLKQKEKKNE"
        assert record_qyv7.sequence == expected_seq_qyv7
        assert len(record_qyv7.go_annotations) == 10  # CCO annotations for this protein
        
        # Check A0A024QZE7 
        record_qze7 = dataset.records["A0A024QZE7"]
        assert len(record_qze7.go_annotations) == 13  # CCO annotations for this protein
        qze7_terms = {ann.term_id for ann in record_qze7.go_annotations}
        expected_qze7_terms = {
            "GO:0005575", "GO:0005622", "GO:0005737", "GO:0005829", "GO:0005925",
            "GO:0030054", "GO:0030055", "GO:0043226", "GO:0043227", "GO:0043229", 
            "GO:0043231", "GO:0070161", "GO:0110165"
        }
        assert qze7_terms == expected_qze7_terms
    
    def test_load_blastknn_with_profuse_loader_registry(self):
        """Test that BlastKNN can be loaded through the ProFuSE loader registry system."""
        from profuse.data.io.loader_registry import get_loader
        
        # Test that all BlastKNN loaders are registered and accessible
        blastknn_loader = get_loader("blastknn")
        training_loader = get_loader("blastknn_training") 
        validation_loader = get_loader("blastknn_validation")
        
        assert callable(blastknn_loader)
        assert callable(training_loader)
        assert callable(validation_loader)
        
        # Test that the loader functions are the correct ones
        assert blastknn_loader.__name__ == "_load_blastknn"
        assert training_loader.__name__ == "_load_blastknn_training"
        assert validation_loader.__name__ == "_load_blastknn_validation"


class TestIOEdgeCases:
    """Test edge cases and error handling for I/O operations."""
    
    def test_load_cafa5_file_not_found(self):
        """Test CAFA5 loading with non-existent file."""
        with pytest.raises(FileNotFoundError):
            cafa.load_cafa5("nonexistent_path")
    
    def test_load_pdbch_file_not_found(self):
        """Test PDBCH loading with non-existent file."""
        with pytest.raises(FileNotFoundError):
            pdbch.load_pdbch("nonexistent_path")
    
    def test_write_cafa5_invalid_path(self, tmp_path):
        """Test CAFA5 writing with invalid path."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00533")
        dataset.add_record(record)
        
        # Try to write to a directory instead of a file
        invalid_path = tmp_path / "invalid_dir"
        invalid_path.mkdir()
        
        with pytest.raises(IsADirectoryError):
            cafa.write_cafa5(dataset, str(invalid_path))
    
    def test_write_pdbch_invalid_path(self, tmp_path):
        """Test PDBCH writing with invalid path."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="1ABC_A")
        dataset.add_record(record)
        
        # Try to write to a directory instead of a file
        invalid_path = tmp_path / "invalid_dir"
        invalid_path.mkdir()
        
        with pytest.raises(IsADirectoryError):
            pdbch.write_pdbch(dataset, str(invalid_path))
    
    def test_load_cafa5_malformed_data(self, tmp_path):
        """Test CAFA5 loading with malformed data."""
        # Create directory structure
        train_dir = tmp_path / "malformed_cafa5" / "Train"
        train_dir.mkdir(parents=True)
        
        # Create malformed train_sequences.fasta
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            f.write(">P00533\nMKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
            f.write("invalid_fasta_entry\n")  # Malformed entry
            f.write(">A0A009IHW8\nMKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG\n")
        
        # Create train_terms.tsv
        terms_file = train_dir / "train_terms.tsv"
        with open(terms_file, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("A0A009IHW8\tGO:0005622\tCCO\n")
        
        # Create train_taxonomy.tsv
        taxonomy_file = train_dir / "train_taxonomy.tsv"
        with open(taxonomy_file, 'w', newline='') as f:
            f.write("EntryID\ttaxonomyID\n")
            f.write("P00533\t9606\n")
            f.write("A0A009IHW8\t9606\n")
        
        # Should handle malformed data gracefully
        dataset = cafa.load_cafa5(str(train_dir.parent))
        
        assert len(dataset.records) == 2  # Should still load valid entries
        assert "P00533" in dataset.records
        assert "A0A009IHW8" in dataset.records
    
    def test_load_pdbch_malformed_headers(self, tmp_path):
        """Test PDBCH loading with malformed headers."""
        # Create directory structure
        data_dir = tmp_path / "malformed_pdbch"
        data_dir.mkdir()

        # Malformed nrPDB-GO_annot.tsv (e.g., missing required header line)
        (data_dir / "nrPDB-GO_annot.tsv").write_text(
            "### GO-terms (molecular_function)\n"
            "GO:0003674\tGO:0003824\n"
            "### Invalid header\n"  # Malformed header
            "some invalid content\n"
            "### GO-terms (biological_process)\n"
            "GO:0008150\n"
            "### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)\n"
            "1ABC_A\tGO:0003674\tGO:0008150\t\n"
        )

        # Minimal split files so loader doesn’t crash on missing splits
        for split in ["train", "valid", "test"]:
            (data_dir / f"nrPDB-GO_{split}.txt").write_text("1ABC_A\n")

        # Now assert the loader reacts as intended to malformed headers
        with pytest.raises(ValueError):
            pdbch.load_pdbch(str(data_dir))
            
        # # Create annotations.tsv with malformed headers
        # annotations_file = data_dir / "annotations.tsv"
        # with open(annotations_file, 'w') as f:
        #     f.write("### GO-terms (molecular_function)\n")
        #     f.write("GO:0003674\tGO:0003824\n")
        #     f.write("### Invalid header\n")  # Malformed header
        #     f.write("some invalid content\n")
        #     f.write("### GO-terms (biological_process)\n")
        #     f.write("GO:0008150\n")
        #     f.write("### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)\n")
        #     f.write("1ABC_A\tGO:0003674\tGO:0008150\t\n")
        
        # # Create split files
        # train_file = data_dir / "train.txt"
        # with open(train_file, 'w') as f:
        #     f.write("1ABC_A\n")
        
        # val_file = data_dir / "validation.txt"
        # with open(val_file, 'w') as f:
        #     pass
        
        # test_file = data_dir / "test.txt"
        # with open(test_file, 'w') as f:
        #     pass
        
        # # Should handle malformed headers gracefully
        # dataset = pdbch.load_pdbch(str(data_dir))
        
        # assert len(dataset.records) == 1
        # assert "1ABC_A" in dataset.records
        # assert len(dataset.records["1ABC_A"].go_annotations) == 2
    


class TestIOIntegration:
    """Test integration scenarios and complex I/O operations."""
    
    def test_format_interoperability(self, tmp_path):
        """Test interoperability between CAFA5 and PDBCH formats."""
        # Create CAFA5 directory structure
        cafa5_dir = tmp_path / "test_cafa5"
        train_dir = cafa5_dir / "Train"
        train_dir.mkdir(parents=True)
        
        # Create train_sequences.fasta
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            f.write(">1abc_A\nMKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
            f.write(">2xyz_B\nMKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG\n")
        
        # Create train_terms.tsv
        terms_file = train_dir / "train_terms.tsv"
        with open(terms_file, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
            f.write("1abc_A\tGO:0003674\tMFO\n")
            f.write("1abc_A\tGO:0008150\tBPO\n")
            f.write("2xyz_B\tGO:0005622\tCCO\n")
        
        # Create train_taxonomy.tsv
        taxonomy_file = train_dir / "train_taxonomy.tsv"
        with open(taxonomy_file, 'w', newline='') as f:
            f.write("EntryID\ttaxonomyID\n")
            f.write("1abc_A\t9606\n")
            f.write("2xyz_B\t9606\n")
        
        # Load CAFA5 dataset
        cafa5_dataset = cafa.load_cafa5(str(cafa5_dir))
        
        # Create PDBCH directory structure
        pdbch_dir = tmp_path / "test_pdbch"
        pdbch_dir.mkdir()
        
        # Create nrPDB-GO_annot.tsv
        annotations_file = pdbch_dir / "nrPDB-GO_annot.tsv"
        with open(annotations_file, 'w') as f:
            f.write("### GO-terms (molecular_function)\n")
            f.write("GO:0003674\n")
            f.write("### GO-names (molecular_function)\n")
            f.write("molecular_function\n")
            f.write("### GO-terms (biological_process)\n")
            f.write("GO:0008150\n")
            f.write("### GO-names (biological_process)\n")
            f.write("biological_process\n")
            f.write("### GO-terms (cellular_component)\n")
            f.write("GO:0005622\n")
            f.write("### GO-names (cellular_component)\n")
            f.write("cellular_component\n")
            f.write("### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)\n")
            f.write("1ABC-A\tGO:0003674\tGO:0008150\t\n")
            f.write("2XYZ-B\t\t\tGO:0005622\n")
        
        # Create split files
        train_file = pdbch_dir / "nrPDB-GO_train.txt"
        with open(train_file, 'w') as f:
            f.write("1ABC-A\n")
            f.write("2XYZ-B\n")

        val_file = pdbch_dir / "nrPDB-GO_valid.txt"
        with open(val_file, 'w') as f:
            pass

        test_file = pdbch_dir / "nrPDB-GO_test.txt"
        with open(test_file, 'w') as f:
            pass

        pdb_dir = pdbch_dir / "pdb"
        pdb_dir.mkdir()
        (pdb_dir / "1ABC-A_0.pdb").touch()
        (pdb_dir / "2XYZ-B_1.pdb").touch()
        
        # Load PDBCH dataset
        pdbch_dataset = pdbch.load_pdbch(str(pdbch_dir))
        
        # Compare datasets
        assert len(cafa5_dataset.records) == len(pdbch_dataset.records)
        assert set(cafa5_dataset.records.keys()) == set(pdbch_dataset.records.keys())
        
        for uid in cafa5_dataset.records:
            cafa5_record = cafa5_dataset.records[uid]
            pdbch_record = pdbch_dataset.records[uid]
            
            # Compare annotations (order might differ)
            cafa5_terms = {(ann.term_id, ann.aspect) for ann in cafa5_record.go_annotations}
            pdbch_terms = {(ann.term_id, ann.aspect) for ann in pdbch_record.go_annotations}
            assert cafa5_terms == pdbch_terms
    
    def test_large_dataset_handling(self, tmp_path):
        """Test handling of large datasets."""
        # Create large CAFA5 directory structure
        large_dir = tmp_path / "large_cafa5"
        train_dir = large_dir / "Train"
        train_dir.mkdir(parents=True)
        
        # Create large train_sequences.fasta
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            for i in range(1000):
                f.write(f">PROT{i:04d}\nMKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
        
        # Create large train_terms.tsv
        terms_file = train_dir / "train_terms.tsv"
        with open(terms_file, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
            for i in range(1000):
                f.write(f"PROT{i:04d}\tGO:0003674\tMFO\n")
                f.write(f"PROT{i:04d}\tGO:0008150\tBPO\n")
        
        # Create large train_taxonomy.tsv
        taxonomy_file = train_dir / "train_taxonomy.tsv"
        with open(taxonomy_file, 'w', newline='') as f:
            f.write("EntryID\ttaxonomyID\n")
            for i in range(1000):
                f.write(f"PROT{i:04d}\t9606\n")
        
        # Load large dataset
        large_dataset = cafa.load_cafa5(str(large_dir))
        
        assert len(large_dataset.records) == 1000
        assert "PROT0000" in large_dataset.records
        assert "PROT0999" in large_dataset.records
        
        # Check a few random records
        for i in [0, 500, 999]:
            uid = f"PROT{i:04d}"
            assert uid in large_dataset.records
            record = large_dataset.records[uid]
            assert len(record.go_annotations) == 2
    
    def test_mixed_aspect_handling(self, tmp_path):
        """Test handling of mixed GO aspects."""
        # Create CAFA5 directory structure with mixed aspects
        mixed_dir = tmp_path / "mixed_cafa5"
        train_dir = mixed_dir / "Train"
        train_dir.mkdir(parents=True)
        
        # Create train_sequences.fasta
        fasta_file = train_dir / "train_sequences.fasta"
        with open(fasta_file, 'w') as f:
            f.write(">P00533\nMKLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
            f.write(">A0A009IHW8\nMKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG\n")
            f.write(">X6RM59\nMKLLIVTFCLVFAYAGAGEVSGLTHPNFHPESATFVVDITENSTEYKEGKVVLLTFLTQTI\n")
        
        # Create train_terms.tsv with mixed aspects
        terms_file = train_dir / "train_terms.tsv"
        with open(terms_file, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
            # P00533: MFO and BPO
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("P00533\tGO:0008150\tBPO\n")
            # A0A009IHW8: BPO and CCO
            f.write("A0A009IHW8\tGO:0008152\tBPO\n")
            f.write("A0A009IHW8\tGO:0005622\tCCO\n")
            # X6RM59: MFO, BPO, and CCO
            f.write("X6RM59\tGO:0003824\tMFO\n")
            f.write("X6RM59\tGO:0009987\tBPO\n")
            f.write("X6RM59\tGO:0005737\tCCO\n")
        
        # Create train_taxonomy.tsv
        taxonomy_file = train_dir / "train_taxonomy.tsv"
        with open(taxonomy_file, 'w', newline='') as f:
            f.write("EntryID\ttaxonomyID\n")
            f.write("P00533\t9606\n")
            f.write("A0A009IHW8\t9606\n")
            f.write("X6RM59\t9606\n")
        
        # Load dataset
        mixed_dataset = cafa.load_cafa5(str(mixed_dir))
        
        assert len(mixed_dataset.records) == 3
        
        # Check P00533 (MFO + BPO)
        p00533_record = mixed_dataset.records["P00533"]
        mfo_count = sum(1 for ann in p00533_record.go_annotations if ann.aspect == "MFO")
        bpo_count = sum(1 for ann in p00533_record.go_annotations if ann.aspect == "BPO")
        cco_count = sum(1 for ann in p00533_record.go_annotations if ann.aspect == "CCO")
        assert mfo_count == 1
        assert bpo_count == 1
        assert cco_count == 0
        
        # Check A0A009IHW8 (BPO + CCO)
        a0a009ihw8_record = mixed_dataset.records["A0A009IHW8"]
        mfo_count = sum(1 for ann in a0a009ihw8_record.go_annotations if ann.aspect == "MFO")
        bpo_count = sum(1 for ann in a0a009ihw8_record.go_annotations if ann.aspect == "BPO")
        cco_count = sum(1 for ann in a0a009ihw8_record.go_annotations if ann.aspect == "CCO")
        assert mfo_count == 0
        assert bpo_count == 1
        assert cco_count == 1
        
        # Check X6RM59 (MFO + BPO + CCO)
        x6rm59_record = mixed_dataset.records["X6RM59"]
        mfo_count = sum(1 for ann in x6rm59_record.go_annotations if ann.aspect == "MFO")
        bpo_count = sum(1 for ann in x6rm59_record.go_annotations if ann.aspect == "BPO")
        cco_count = sum(1 for ann in x6rm59_record.go_annotations if ann.aspect == "CCO")
        assert mfo_count == 1
        assert bpo_count == 1
        assert cco_count == 1 


class TestProteinDatasetLoading:
    def test_load_from_path_infers_dataset_directory(self, tmp_path):
        dataset_dir = tmp_path / "dataset_dir"
        dataset_dir.mkdir()

        dataset = ProteinDataset()
        dataset.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEP",
                structures={
                    "pdb:1ABC_A": StructureInfo(source="pdb", structure_id="1ABC_A"),
                },
            )
        }
        dataset.save(dataset_dir / "dataset.json", fmt="json")

        loaded = ProteinDataset.load_from_path(dataset_dir)
        record = loaded.records["P00533"]

        assert len(record.structures) == 1
        assert next(iter(record.structures.values())).structure_id == "1ABC_A"

    def test_load_from_path_reconstructs_parquet_structure_ids(self, monkeypatch, tmp_path):
        parquet_path = tmp_path / "dataset.parquet"
        parquet_path.write_text("")

        monkeypatch.setattr(
            pd,
            "read_parquet",
            lambda _: pd.DataFrame(
                [
                    {
                        "uid": "P00533",
                        "sequence": "MKTVRQERLKSIVRILERSKEP",
                        "taxon_id": None,
                        "go_terms": "",
                        "go_aspects": "",
                        "go_codes": "",
                        "structures": "pdb:1ABC_A;afdb:AF-P00533-F1",
                    }
                ]
            ),
        )

        loaded = ProteinDataset.load_from_path(parquet_path)
        record = loaded.records["P00533"]

        assert {structure.source for structure in record.structures.values()} == {"pdb", "afdb"}
        assert {structure.structure_id for structure in record.structures.values()} == {
            "1ABC_A",
            "AF-P00533-F1",
        }


class TestProfuseCafa5SplitLoader:
    """The registered profuse-cafa5 loader keeps proteins listed in more than one split."""

    SEQ = "MKTVRQERLKSIVRILERSKEPVSGAQLAEEL"

    def _write_split(self, root, split, rows):
        uids = list(dict.fromkeys(uid for uid, _, _ in rows))
        with open(root / f"{split}_sequences.fasta", "w") as f:
            for uid in uids:
                f.write(f">{uid}\n{self.SEQ}\n")
        with open(root / f"{split}_annotations.tsv", "w") as f:
            f.write("EntryID\tterm\taspect\n")
            for uid, term, aspect in rows:
                f.write(f"{uid}\t{term}\t{aspect}\n")

    def _load_with_shared_protein(self, root):
        # P2 is a limited-knowledge protein: annotated in val, gains a new term in test.
        self._write_split(root, "train", [("P1", "GO:0008152", "BPO")])
        self._write_split(root, "val", [("P2", "GO:0016799", "MFO"), ("P3", "GO:0005622", "CCO")])
        self._write_split(root, "test", [("P2", "GO:0003824", "MFO")])
        return get_loader("profuse-cafa5")(str(root))

    @staticmethod
    def _fasta_ids(path):
        return [line[1:].strip() for line in open(path) if line.startswith(">")]

    @staticmethod
    def _annotation_rows(path):
        lines = open(path).read().splitlines()[1:]
        return sorted(tuple(line.split("\t")) for line in lines)

    def test_protein_in_val_and_test_is_kept_in_both(self, tmp_path):
        dataset = self._load_with_shared_protein(tmp_path)

        by_split = {}
        for rec in dataset.records.values():
            by_split.setdefault(rec.metadata["split"], []).append(rec)
        assert sorted(r.uid for r in by_split["val"]) == ["P2", "P3"]
        assert [r.uid for r in by_split["test"]] == ["P2"]
        val_p2 = next(r for r in by_split["val"] if r.uid == "P2")
        assert [a.term_id for a in val_p2.go_annotations] == ["GO:0016799"]
        assert [a.term_id for a in by_split["test"][0].go_annotations] == ["GO:0003824"]
        assert dataset.metadata["splits"] == {"train": {"P1"}, "val": {"P2", "P3"}, "test": {"P2"}}
        assert dataset.metadata["name"] == "profuse-cafa5"

    def test_ids_are_real_uids_not_suffixed_keys(self, tmp_path):
        dataset = self._load_with_shared_protein(tmp_path)
        assert "P2_1" in dataset.records  # storage key of the test copy

        assert dataset.get_protein_ids() == ["P1", "P2", "P3"]
        assert set(dataset.get_sequences()) == {"P1", "P2", "P3"}
        assert dataset.get_annotations()["P2"] == ["GO:0016799", "GO:0003824"]

        test = dataset.get_split("test")
        assert list(test.records) == ["P2"]
        assert [a.term_id for a in test.records["P2"].go_annotations] == ["GO:0003824"]
        assert list(test.filter_by_protein_ids(test.get_protein_ids(), inplace=False).records) == ["P2"]
        val = dataset.get_split("val")
        assert [a.term_id for a in val.records["P2"].go_annotations] == ["GO:0016799"]

    @pytest.mark.parametrize("fmt, name", [
        ("parquet", "dataset.parquet"),
        ("hdf5", "dataset.h5"),
        ("json", "dataset.json"),
    ])
    def test_save_load_round_trip_keeps_both_copies(self, tmp_path, fmt, name):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        dataset = self._load_with_shared_protein(data_dir)

        dataset.save(tmp_path / name, fmt=fmt)
        loaded = ProteinDataset()
        loaded.load(tmp_path / name, format=fmt)

        assert len(loaded.records) == 4
        assert sorted(rec.uid for rec in loaded.records.values()) == ["P1", "P2", "P2", "P3"]
        assert loaded.get_protein_ids() == ["P1", "P2", "P3"]
        for split, expected in [("train", ["P1"]), ("val", ["P2", "P3"]), ("test", ["P2"])]:
            assert sorted(loaded.get_split(split).records) == expected
        assert [a.term_id for a in loaded.get_split("val").records["P2"].go_annotations] == ["GO:0016799"]
        assert [a.term_id for a in loaded.get_split("test").records["P2"].go_annotations] == ["GO:0003824"]

    def test_writers_use_real_uids(self, tmp_path):
        data_dir = tmp_path / "data"
        out = tmp_path / "out"
        data_dir.mkdir()
        out.mkdir()
        dataset = self._load_with_shared_protein(data_dir)

        # Re-saving the test split writes P2, not P2_1.
        test = dataset.get_split("test")
        test.save_sequences_as_fasta(out / "test_sequences.fasta")
        cafa.write_cafa5(test, str(out / "test_cafa5.tsv"))
        test.save_annotations(out / "test_annotations.tsv")
        test.save_protein_ids(out / "test.txt")
        assert self._fasta_ids(out / "test_sequences.fasta") == ["P2"]
        assert self._annotation_rows(out / "test_cafa5.tsv") == [("P2", "GO:0003824", "MFO")]
        assert self._annotation_rows(out / "test_annotations.tsv") == [("P2", "GO:0003824", "MFO")]
        assert open(out / "test.txt").read().split() == ["P2"]

        test.records["P2"].metadata["splits"] = {"temporal": {"is_lk": True}}
        test.save_protein_ids(out / "test_meta.csv")
        assert pd.read_csv(out / "test_meta.csv")["uid"].tolist() == ["P2"]

        # The merged dataset writes each protein once; P2's annotations are the union.
        dataset.save_sequences_as_fasta(out / "all.fasta")
        cafa.write_cafa5(dataset, str(out / "all_cafa5.tsv"))
        dataset.save_annotations(out / "all_annotations.tsv")
        dataset.save_protein_ids(out / "all.txt")
        assert self._fasta_ids(out / "all.fasta") == ["P1", "P2", "P3"]
        expected = [
            ("P1", "GO:0008152", "BPO"),
            ("P2", "GO:0003824", "MFO"),
            ("P2", "GO:0016799", "MFO"),
            ("P3", "GO:0005622", "CCO"),
        ]
        assert self._annotation_rows(out / "all_cafa5.tsv") == expected
        assert self._annotation_rows(out / "all_annotations.tsv") == expected
        assert open(out / "all.txt").read().split() == ["P1", "P2", "P3"]

        pdbch.write_pdbch(dataset, str(out / "all_pdbch.tsv"))
        rows = [line.split("\t") for line in open(out / "all_pdbch.tsv").read().splitlines()]
        data_rows = rows[rows.index(next(r for r in rows if r[0] == "### PDB-chain")) + 1:]
        assert [r[0] for r in data_rows] == ["P1", "P2", "P3"]
        assert data_rows[1][1] == "GO:0016799,GO:0003824"
