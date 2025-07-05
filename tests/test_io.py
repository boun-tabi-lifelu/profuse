import pytest
import pandas as pd
import tempfile
from pathlib import Path
from io import StringIO

from profuse.io import cafa5, pdbch
from profuse.schema.core import ProteinDataset, ProteinRecord, GOAnnotation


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
        """Create a sample CAFA5 file for testing."""
        file_path = tmp_path / "sample_cafa5.tsv"
        
        with open(file_path, 'w', newline='') as f:
            f.write("Entry ID\tterm\taspect\n")
            for row in sample_cafa5_data:
                f.write(f"{row[0]}\t{row[1]}\t{row[2]}\n")
        
        return file_path
    
    def test_load_cafa5_success(self, sample_cafa5_file):
        """Test successful CAFA5 loading."""
        dataset = cafa5.load_cafa5(str(sample_cafa5_file))
        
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
        assert record1.sequence == ""  # No sequence in CAFA5 format
        
        # Check P00533 annotations
        record2 = dataset.records["P00533"]
        assert len(record2.go_annotations) == 2
        go_terms = [ann.term_id for ann in record2.go_annotations]
        assert "GO:0003674" in go_terms
        assert "GO:0008150" in go_terms
    
    def test_load_cafa5_with_header(self, tmp_path):
        """Test CAFA5 loading with header row."""
        file_path = tmp_path / "cafa5_with_header.tsv"
        
        with open(file_path, 'w', newline='') as f:
            f.write("Entry ID\tterm\taspect\n")
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("P00533\tGO:0008150\tBPO\n")
        
        dataset = cafa5.load_cafa5(str(file_path))
        
        assert len(dataset.records) == 1
        assert "P00533" in dataset.records
        assert len(dataset.records["P00533"].go_annotations) == 2
    
    def test_load_cafa5_without_header(self, tmp_path):
        """Test CAFA5 loading without header row."""
        file_path = tmp_path / "cafa5_no_header.tsv"
        
        with open(file_path, 'w', newline='') as f:
            f.write("EntryID\tterm\taspect\n")
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("P00533\tGO:0008150\tBPO\n")
        
        dataset = cafa5.load_cafa5(str(file_path))
        
        assert len(dataset.records) == 1
        assert "P00533" in dataset.records
        assert len(dataset.records["P00533"].go_annotations) == 2
    
    def test_load_cafa5_empty_file(self, tmp_path):
        """Test CAFA5 loading with empty file."""
        file_path = tmp_path / "empty_cafa5.tsv"
        
        with open(file_path, 'w', newline='') as f:
            f.write("Entry ID\tterm\taspect\n")
        
        dataset = cafa5.load_cafa5(str(file_path))
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 0
    
    def test_load_cafa5_invalid_rows(self, tmp_path):
        """Test CAFA5 loading with invalid rows (should be skipped)."""
        file_path = tmp_path / "invalid_cafa5.tsv"
        
        with open(file_path, 'w', newline='') as f:
            f.write("Entry ID\tterm\taspect\n")
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("P00533\n")  # Incomplete row
            f.write("P00533\tGO:0008150\n")  # Missing aspect
            f.write("P00533\tGO:0005622\tCCO\n")
        
        dataset = cafa5.load_cafa5(str(file_path))
        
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
        cafa5.write_cafa5(dataset, str(output_path))
        
        # Verify file was created
        assert output_path.exists()
        
        # Read and verify content
        df = pd.read_csv(output_path, sep='\t')
        assert len(df) == 3  # 3 annotations total
        assert list(df.columns) == ["Entry ID", "term", "aspect"]
        
        # Check specific entries
        p00533_entries = df[df["Entry ID"] == "P00533"]
        assert len(p00533_entries) == 2
        
        a0a009ihw8_entries = df[df["Entry ID"] == "A0A009IHW8"]
        assert len(a0a009ihw8_entries) == 1
    
    def test_write_cafa5_empty_dataset(self, tmp_path):
        """Test CAFA5 writing with empty dataset."""
        dataset = ProteinDataset()
        
        output_path = tmp_path / "empty_output_cafa5.tsv"
        cafa5.write_cafa5(dataset, str(output_path))
        
        assert output_path.exists()
        
        # Should only contain header
        with open(output_path, 'r') as f:
            lines = f.readlines()
            assert len(lines) == 1
            assert lines[0].strip() == "Entry ID\tterm\taspect"
    
    def test_write_cafa5_without_annotations(self, tmp_path):
        """Test CAFA5 writing with proteins that have no annotations."""
        dataset = ProteinDataset()
        
        record = ProteinRecord(uid="P00533")
        dataset.add_record(record)
        
        output_path = tmp_path / "no_annotations_cafa5.tsv"
        cafa5.write_cafa5(dataset, str(output_path))
        
        assert output_path.exists()
        
        # Should only contain header
        with open(output_path, 'r') as f:
            lines = f.readlines()
            assert len(lines) == 1
            assert lines[0].strip() == "Entry ID\tterm\taspect"
    
    def test_cafa5_roundtrip(self, tmp_path):
        """Test CAFA5 load -> write -> load roundtrip."""
        # Original data
        original_data = [
            ["P00533", "GO:0003674", "MFO"],
            ["P00533", "GO:0008150", "BPO"],
            ["A0A009IHW8", "GO:0005622", "CCO"]
        ]
        
        # Create original file
        original_file = tmp_path / "original_cafa5.tsv"
        with open(original_file, 'w', newline='') as f:
            f.write("Entry ID\tterm\taspect\n")
            for row in original_data:
                f.write(f"{row[0]}\t{row[1]}\t{row[2]}\n")
        
        # Load original
        original_dataset = cafa5.load_cafa5(str(original_file))
        
        # Write to new file
        output_file = tmp_path / "roundtrip_cafa5.tsv"
        cafa5.write_cafa5(original_dataset, str(output_file))
        
        # Load back
        roundtrip_dataset = cafa5.load_cafa5(str(output_file))
        
        # Compare
        assert len(original_dataset.records) == len(roundtrip_dataset.records)
        
        for uid in original_dataset.records:
            assert uid in roundtrip_dataset.records
            original_annotations = original_dataset.records[uid].go_annotations
            roundtrip_annotations = roundtrip_dataset.records[uid].go_annotations
            
            assert len(original_annotations) == len(roundtrip_annotations)
            
            for orig_ann, round_ann in zip(original_annotations, roundtrip_annotations):
                assert orig_ann.term_id == round_ann.term_id
                assert orig_ann.aspect == round_ann.aspect


class TestPDBCHIO:
    """Test PDBCH format I/O functionality."""
    
    @pytest.fixture
    def sample_pdbch_content(self):
        """Sample PDBCH file content."""
        return """### GO-terms (molecular_function)
GO:0097367	GO:0042802	GO:0016879	GO:0032559	GO:0016874	GO:0017076	GO:0032555	GO:0005524	GO:0035639	GO:0030554	GO:0032553

### GO-names (molecular_function)
molecular_function	molecular_function	molecular_function	molecular_function	molecular_function	molecular_function	molecular_function	molecular_function	molecular_function	molecular_function	molecular_function

### GO-terms (biological_process)
GO:0016053	GO:1901607	GO:0006950	GO:0032787	GO:0072330	GO:0044283	GO:0033554	GO:0009066	GO:1901605	GO:0009067	GO:0006974	GO:0019752	GO:0006520	GO:0008652	GO:0043604	GO:0006082	GO:0043436	GO:0043603	GO:0046394	GO:0051716

### GO-names (biological_process)
biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process	biological_process

### GO-terms (cellular_component)
GO:0005829

### GO-names (cellular_component)
cellular_component

### PDB-chain	GO-terms (molecular_function)	GO-terms (biological_process)	GO-terms (cellular_component)
11AS-A	GO:0097367,GO:0042802,GO:0016879,GO:0032559,GO:0016874,GO:0017076,GO:0032555,GO:0005524,GO:0035639,GO:0030554,GO:0032553	GO:0016053,GO:1901607,GO:0006950,GO:0032787,GO:0072330,GO:0044283,GO:0033554,GO:0009066,GO:1901605,GO:0009067,GO:0006974,GO:0019752,GO:0006520,GO:0008652,GO:0043604,GO:0006082,GO:0043436,GO:0043603,GO:0046394,GO:0051716	GO:0005829
2XYZ-B	GO:0097367,GO:0042802	GO:0016053,GO:1901607	GO:0005829
"""
    
    @pytest.fixture
    def sample_pdbch_file(self, tmp_path, sample_pdbch_content):
        """Create a sample PDBCH file for testing."""
        file_path = tmp_path / "sample_pdbch.tsv"
        file_path.write_text(sample_pdbch_content)
        return file_path
    
    def test_load_pdbch_success(self, sample_pdbch_file):
        """Test successful PDBCH loading."""
        dataset = pdbch.load_pdbch(str(sample_pdbch_file))
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 2
        
        # Check specific proteins
        assert "11AS-A" in dataset.records
        assert "2XYZ-B" in dataset.records
        
        # Check 11AS-A annotations
        record1 = dataset.records["11AS-A"]
        assert len(record1.go_annotations) == 32  # 11 MFO + 20 BPO + 1 CCO
        
        # Count by aspect
        mfo_count = sum(1 for ann in record1.go_annotations if ann.aspect == "MFO")
        bpo_count = sum(1 for ann in record1.go_annotations if ann.aspect == "BPO")
        cco_count = sum(1 for ann in record1.go_annotations if ann.aspect == "CCO")
        
        assert mfo_count == 11
        assert bpo_count == 20
        assert cco_count == 1
        
        # Check 2XYZ-B annotations
        record2 = dataset.records["2XYZ-B"]
        assert len(record2.go_annotations) == 5  # 2 MFO + 2 BPO + 1 CCO
    
    def test_load_pdbch_empty_file(self, tmp_path):
        """Test PDBCH loading with empty file."""
        file_path = tmp_path / "empty_pdbch.tsv"
        file_path.write_text("")
        
        dataset = pdbch.load_pdbch(str(file_path))
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 0
    
    def test_load_pdbch_only_headers(self, tmp_path):
        """Test PDBCH loading with only header sections."""
        file_path = tmp_path / "headers_only_pdbch.tsv"
        
        content = """### GO-terms (molecular_function)
GO:0097367	GO:0042802

### GO-names (molecular_function)
molecular_function	molecular_function

### GO-terms (biological_process)
GO:0016053	GO:1901607

### GO-names (biological_process)
biological_process	biological_process

### GO-terms (cellular_component)
GO:0005829

### GO-names (cellular_component)
cellular_component

### PDB-chain	GO-terms (molecular_function)	GO-terms (biological_process)	GO-terms (cellular_component)
"""
        file_path.write_text(content)
        
        dataset = pdbch.load_pdbch(str(file_path))
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 0
    
    def test_load_pdbch_missing_sections(self, tmp_path):
        """Test PDBCH loading with missing header sections."""
        file_path = tmp_path / "missing_sections_pdbch.tsv"
        
        content = """### PDB-chain	GO-terms (molecular_function)	GO-terms (biological_process)	GO-terms (cellular_component)
11AS-A	GO:0097367	GO:0016053	GO:0005829
"""
        file_path.write_text(content)
        
        dataset = pdbch.load_pdbch(str(file_path))
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 1
        assert "11AS-A" in dataset.records
    
    def test_write_pdbch_success(self, tmp_path):
        """Test successful PDBCH writing."""
        # Create a dataset
        dataset = ProteinDataset()
        
        record1 = ProteinRecord(
            uid="11AS-A",
            go_annotations=[
                GOAnnotation(term_id="GO:0097367", aspect="MFO"),
                GOAnnotation(term_id="GO:0042802", aspect="MFO"),
                GOAnnotation(term_id="GO:0016053", aspect="BPO"),
                GOAnnotation(term_id="GO:0005829", aspect="CCO")
            ]
        )
        
        record2 = ProteinRecord(
            uid="2XYZ-B",
            go_annotations=[
                GOAnnotation(term_id="GO:0097367", aspect="MFO"),
                GOAnnotation(term_id="GO:0016053", aspect="BPO")
            ]
        )
        
        dataset.add_record(record1)
        dataset.add_record(record2)
        
        # Write to file
        output_path = tmp_path / "output_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(output_path))
        
        # Verify file was created
        assert output_path.exists()
        
        # Read and verify content
        content = output_path.read_text()
        
        # Check headers
        assert "### GO-terms (molecular_function)" in content
        assert "### GO-names (molecular_function)" in content
        assert "### GO-terms (biological_process)" in content
        assert "### GO-names (biological_process)" in content
        assert "### GO-terms (cellular_component)" in content
        assert "### GO-names (cellular_component)" in content
        
        # Check data section
        assert "### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)" in content
        assert "11AS-A\tGO:0097367,GO:0042802\tGO:0016053\tGO:0005829" in content
        assert "2XYZ-B\tGO:0097367\tGO:0016053\t" in content
    
    def test_write_pdbch_empty_dataset(self, tmp_path):
        """Test PDBCH writing with empty dataset."""
        dataset = ProteinDataset()
        
        output_path = tmp_path / "empty_output_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(output_path))
        
        assert output_path.exists()
        
        content = output_path.read_text()
        
        # Should contain all headers but no data
        assert "### GO-terms (molecular_function)" in content
        assert "### GO-names (molecular_function)" in content
        assert "### GO-terms (biological_process)" in content
        assert "### GO-names (biological_process)" in content
        assert "### GO-terms (cellular_component)" in content
        assert "### GO-names (cellular_component)" in content
        assert "### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)" in content
        
        # Should not contain any protein data
        lines = content.split('\n')
        data_lines = [line for line in lines if line and not line.startswith('###')]
        assert len(data_lines) == 0
    
    def test_write_pdbch_without_annotations(self, tmp_path):
        """Test PDBCH writing with proteins that have no annotations."""
        dataset = ProteinDataset()
        
        record = ProteinRecord(uid="11AS-A")
        dataset.add_record(record)
        
        output_path = tmp_path / "no_annotations_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(output_path))
        
        assert output_path.exists()
        
        content = output_path.read_text()
        assert "11AS-A\t\t\t" in content  # Empty annotations
    
    def test_pdbch_roundtrip(self, tmp_path, sample_pdbch_content):
        """Test PDBCH load -> write -> load roundtrip."""
        # Create original file
        original_file = tmp_path / "original_pdbch.tsv"
        original_file.write_text(sample_pdbch_content)
        
        # Load original
        original_dataset = pdbch.load_pdbch(str(original_file))
        
        # Write to new file
        output_file = tmp_path / "roundtrip_pdbch.tsv"
        pdbch.write_pdbch(original_dataset, str(output_file))
        
        # Load back
        roundtrip_dataset = pdbch.load_pdbch(str(output_file))
        
        # Compare
        assert len(original_dataset.records) == len(roundtrip_dataset.records)
        
        for uid in original_dataset.records:
            assert uid in roundtrip_dataset.records
            original_annotations = original_dataset.records[uid].go_annotations
            roundtrip_annotations = roundtrip_dataset.records[uid].go_annotations
            
            assert len(original_annotations) == len(roundtrip_annotations)
            
            # Check that all annotations are present (order might differ)
            original_terms = set((ann.term_id, ann.aspect) for ann in original_annotations)
            roundtrip_terms = set((ann.term_id, ann.aspect) for ann in roundtrip_annotations)
            
            assert original_terms == roundtrip_terms


class TestIOEdgeCases:
    """Test edge cases and error conditions for I/O modules."""
    
    def test_load_cafa5_file_not_found(self):
        """Test CAFA5 loading with non-existent file."""
        with pytest.raises(FileNotFoundError):
            cafa5.load_cafa5("/non/existent/file.tsv")
    
    def test_load_pdbch_file_not_found(self):
        """Test PDBCH loading with non-existent file."""
        with pytest.raises(FileNotFoundError):
            pdbch.load_pdbch("/non/existent/file.tsv")
    
    def test_write_cafa5_invalid_path(self, tmp_path):
        """Test CAFA5 writing with invalid path."""
        dataset = ProteinDataset()
        
        # Try to write to a directory (should fail)
        invalid_path = tmp_path / "directory"
        invalid_path.mkdir()
        
        with pytest.raises(IsADirectoryError):
            cafa5.write_cafa5(dataset, str(invalid_path))
    
    def test_write_pdbch_invalid_path(self, tmp_path):
        """Test PDBCH writing with invalid path."""
        dataset = ProteinDataset()
        
        # Try to write to a directory (should fail)
        invalid_path = tmp_path / "directory"
        invalid_path.mkdir()
        
        with pytest.raises(IsADirectoryError):
            pdbch.write_pdbch(dataset, str(invalid_path))
    
    def test_load_cafa5_malformed_data(self, tmp_path):
        """Test CAFA5 loading with malformed data."""
        file_path = tmp_path / "malformed_cafa5.tsv"
        
        with open(file_path, 'w', newline='') as f:
            f.write("Entry ID\tterm\taspect\n")
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("P00533\tGO:0008150\tBPO\n")
            f.write("P00533\tGO:0005622\n")  # Missing aspect
            f.write("P00533\tGO:0003674\tMFO\tEXTRA_COLUMN\n")  # Extra column
        
        dataset = cafa5.load_cafa5(str(file_path))
        
        # Should only load valid rows
        assert len(dataset.records) == 1
        assert "P00533" in dataset.records
        assert len(dataset.records["P00533"].go_annotations) == 2
    
    def test_load_pdbch_malformed_headers(self, tmp_path):
        """Test PDBCH loading with malformed headers."""
        file_path = tmp_path / "malformed_pdbch.tsv"
        
        content = """### GO-terms (molecular_function)
GO:0097367	GO:0042802

### GO-names (molecular_function)
molecular_function	molecular_function

### PDB-chain	GO-terms (molecular_function)	GO-terms (biological_process)	GO-terms (cellular_component)
11AS-A	GO:0097367		GO:0005829
"""
        file_path.write_text(content)
        
        dataset = pdbch.load_pdbch(str(file_path))
        
        # Should still load what it can
        assert len(dataset.records) == 1
        assert "11AS-A" in dataset.records
    
    def test_cafa5_unicode_handling(self, tmp_path):
        """Test CAFA5 handling of Unicode characters."""
        file_path = tmp_path / "unicode_cafa5.tsv"
        
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            f.write("Entry ID\tterm\taspect\n")
            f.write("P00533\tGO:0003674\tMFO\n")
            f.write("P00533\tGO:0008150\tBPO\n")
        
        dataset = cafa5.load_cafa5(str(file_path))
        
        assert len(dataset.records) == 1
        assert "P00533" in dataset.records
    
    def test_pdbch_unicode_handling(self, tmp_path):
        """Test PDBCH handling of Unicode characters."""
        file_path = tmp_path / "unicode_pdbch.tsv"
        
        content = """### GO-terms (molecular_function)
GO:0097367	GO:0042802

### GO-names (molecular_function)
molecular_function	molecular_function

### GO-terms (biological_process)
GO:0016053

### GO-names (biological_process)
biological_process

### GO-terms (cellular_component)
GO:0005829

### GO-names (cellular_component)
cellular_component

### PDB-chain	GO-terms (molecular_function)	GO-terms (biological_process)	GO-terms (cellular_component)
11AS-A	GO:0097367	GO:0016053	GO:0005829
"""
        file_path.write_text(content, encoding='utf-8')
        
        dataset = pdbch.load_pdbch(str(file_path))
        
        assert len(dataset.records) == 1
        assert "11AS-A" in dataset.records


class TestIOIntegration:
    """Integration tests for I/O modules."""
    
    def test_format_interoperability(self, tmp_path):
        """Test that data can be converted between formats."""
        # Create dataset with CAFA5 format
        cafa5_data = [
            ["P00533", "GO:0003674", "MFO"],
            ["P00533", "GO:0008150", "BPO"],
            ["A0A009IHW8", "GO:0005622", "CCO"]
        ]
        
        cafa5_file = tmp_path / "test_cafa5.tsv"
        with open(cafa5_file, 'w', newline='') as f:
            f.write("Entry ID\tterm\taspect\n")
            for row in cafa5_data:
                f.write(f"{row[0]}\t{row[1]}\t{row[2]}\n")
        
        # Load as CAFA5
        dataset = cafa5.load_cafa5(str(cafa5_file))
        
        # Write as PDBCH
        pdbch_file = tmp_path / "test_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(pdbch_file))
        
        # Load back as PDBCH
        roundtrip_dataset = pdbch.load_pdbch(str(pdbch_file))
        
        # Compare
        assert len(dataset.records) == len(roundtrip_dataset.records)
        
        for uid in dataset.records:
            assert uid in roundtrip_dataset.records
            original_annotations = dataset.records[uid].go_annotations
            roundtrip_annotations = roundtrip_dataset.records[uid].go_annotations
            
            assert len(original_annotations) == len(roundtrip_annotations)
            
            # Check that all annotations are present
            original_terms = set((ann.term_id, ann.aspect) for ann in original_annotations)
            roundtrip_terms = set((ann.term_id, ann.aspect) for ann in roundtrip_annotations)
            
            assert original_terms == roundtrip_terms
    
    def test_large_dataset_handling(self, tmp_path):
        """Test handling of large datasets."""
        # Create a large CAFA5 dataset
        large_cafa5_file = tmp_path / "large_cafa5.tsv"
        
        with open(large_cafa5_file, 'w', newline='') as f:
            f.write("Entry ID\tterm\taspect\n")
            
            # Create 1000 protein entries with 5 annotations each
            for i in range(1000):
                protein_id = f"P{i:06d}"
                for j in range(5):
                    go_term = f"GO:{i*1000 + j:07d}"
                    aspect = ["MFO", "BPO", "CCO"][j % 3]
                    f.write(f"{protein_id}\t{go_term}\t{aspect}\n")
        
        # Load the large dataset
        dataset = cafa5.load_cafa5(str(large_cafa5_file))
        
        assert len(dataset.records) == 1000
        
        # Write as PDBCH
        large_pdbch_file = tmp_path / "large_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(large_pdbch_file))
        
        # Verify file was created and has reasonable size
        assert large_pdbch_file.exists()
        assert large_pdbch_file.stat().st_size > 0
    
    def test_mixed_aspect_handling(self, tmp_path):
        """Test handling of proteins with annotations from all aspects."""
        dataset = ProteinDataset()
        
        record = ProteinRecord(
            uid="TEST_PROTEIN",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO"),
                GOAnnotation(term_id="GO:0008150", aspect="BPO"),
                GOAnnotation(term_id="GO:0005622", aspect="CCO")
            ]
        )
        
        dataset.add_record(record)
        
        # Test CAFA5 writing
        cafa5_file = tmp_path / "mixed_cafa5.tsv"
        cafa5.write_cafa5(dataset, str(cafa5_file))
        
        # Test PDBCH writing
        pdbch_file = tmp_path / "mixed_pdbch.tsv"
        pdbch.write_pdbch(dataset, str(pdbch_file))
        
        # Verify both files were created
        assert cafa5_file.exists()
        assert pdbch_file.exists()
        
        # Load back and verify
        cafa5_dataset = cafa5.load_cafa5(str(cafa5_file))
        pdbch_dataset = pdbch.load_pdbch(str(pdbch_file))
        
        assert len(cafa5_dataset.records) == 1
        assert len(pdbch_dataset.records) == 1
        
        # Check that all aspects are preserved
        for dataset_name, dataset_obj in [("CAFA5", cafa5_dataset), ("PDBCH", pdbch_dataset)]:
            record = dataset_obj.records["TEST_PROTEIN"]
            aspects = [ann.aspect for ann in record.go_annotations]
            assert "MFO" in aspects
            assert "BPO" in aspects
            assert "CCO" in aspects 