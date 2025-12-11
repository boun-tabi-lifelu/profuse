"""Tests for validation utilities."""

import pytest

from profuse.web.api.utils.validators import (
    validate_go_id,
    validate_ontology,
    validate_pdb_id,
    validate_protein_sequence,
    validate_uniprot_id,
)


class TestProteinSequenceValidation:
    """Test protein sequence validation."""
    
    def test_valid_sequence(self):
        """Test valid protein sequence."""
        is_valid, error = validate_protein_sequence("ACDEFGHIKLMNPQRSTVWY")
        assert is_valid is True
        assert error is None
    
    def test_valid_sequence_with_x(self):
        """Test sequence with unknown residues."""
        is_valid, error = validate_protein_sequence("ACDEFGHIKLMNPQRSTVWYX")
        assert is_valid is True
        assert error is None
    
    def test_empty_sequence(self):
        """Test empty sequence."""
        is_valid, error = validate_protein_sequence("")
        assert is_valid is False
        assert "empty" in error.lower()
    
    def test_sequence_too_short(self):
        """Test sequence too short."""
        is_valid, error = validate_protein_sequence("ACDE")
        assert is_valid is False
        assert "short" in error.lower()
    
    def test_sequence_too_long(self):
        """Test sequence too long."""
        is_valid, error = validate_protein_sequence("A" * 10001)
        assert is_valid is False
        assert "long" in error.lower()
    
    def test_invalid_characters(self):
        """Test sequence with invalid characters."""
        is_valid, error = validate_protein_sequence("ACDEFGHIKLMNPQRSTVWYZ")
        assert is_valid is False
        assert "invalid" in error.lower()


class TestGoIdValidation:
    """Test GO ID validation."""
    
    def test_valid_go_id(self):
        """Test valid GO ID."""
        is_valid, error = validate_go_id("GO:0000166")
        assert is_valid is True
        assert error is None
    
    def test_invalid_format(self):
        """Test invalid GO ID format."""
        is_valid, error = validate_go_id("GO:166")
        assert is_valid is False
        assert "invalid" in error.lower()
    
    def test_missing_prefix(self):
        """Test GO ID without prefix."""
        is_valid, error = validate_go_id("0000166")
        assert is_valid is False


class TestUniProtIdValidation:
    """Test UniProt ID validation."""
    
    def test_valid_uniprot_id(self):
        """Test valid UniProt IDs."""
        valid_ids = ["P12345", "Q9Y6K9", "A0A0A0"]
        for uniprot_id in valid_ids:
            is_valid, error = validate_uniprot_id(uniprot_id)
            assert is_valid is True, f"Failed for {uniprot_id}"
            assert error is None
    
    def test_invalid_uniprot_id(self):
        """Test invalid UniProt IDs."""
        invalid_ids = ["12345", "ABCDEF", "P1234"]
        for uniprot_id in invalid_ids:
            is_valid, error = validate_uniprot_id(uniprot_id)
            assert is_valid is False, f"Should fail for {uniprot_id}"


class TestPdbIdValidation:
    """Test PDB ID validation."""
    
    def test_valid_pdb_id(self):
        """Test valid PDB IDs."""
        valid_ids = ["1ABC", "2XYZ", "3a4b"]
        for pdb_id in valid_ids:
            is_valid, error = validate_pdb_id(pdb_id)
            assert is_valid is True, f"Failed for {pdb_id}"
            assert error is None
    
    def test_invalid_pdb_id(self):
        """Test invalid PDB IDs."""
        invalid_ids = ["ABC", "12345", "ABCD"]
        for pdb_id in invalid_ids:
            is_valid, error = validate_pdb_id(pdb_id)
            assert is_valid is False, f"Should fail for {pdb_id}"


class TestOntologyValidation:
    """Test ontology validation."""
    
    def test_valid_ontology(self):
        """Test valid ontologies."""
        for ontology in ["MF", "BP", "CC", "mf", "bp", "cc"]:
            is_valid, error = validate_ontology(ontology)
            assert is_valid is True, f"Failed for {ontology}"
            assert error is None
    
    def test_invalid_ontology(self):
        """Test invalid ontologies."""
        for ontology in ["GO", "XX", "ABC"]:
            is_valid, error = validate_ontology(ontology)
            assert is_valid is False, f"Should fail for {ontology}"
