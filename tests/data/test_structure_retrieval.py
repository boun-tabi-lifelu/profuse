"""
Tests for PDB structure retrieval improvements.
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from profuse.data.dataset import ProteinRecord, StructureInfo, ProteinDataset, GOAnnotation
from profuse.data.pdbe_utils import (
    PDBeBestStructureAPI, 
    parse_best_structure_response, 
    get_pdb_ids_from_best_structures
)


class TestStructureSelection(unittest.TestCase):
    """Test structure selection logic."""
    
    def setUp(self):
        """Set up test data."""
        self.structures = [
            StructureInfo(source="pdb", structure_id="1ABC", resolution=2.0, coverage=0.8, length=200),
            StructureInfo(source="pdb", structure_id="2DEF", resolution=1.5, coverage=0.6, length=150),
            StructureInfo(source="pdb", structure_id="3GHI", resolution=3.0, coverage=0.9, length=250),
            StructureInfo(source="pdb", structure_id="4JKL", resolution=None, coverage=0.5, length=100),
            StructureInfo(source="afdb", structure_id="AF-P12345", coverage=1.0, length=300),
        ]
        
        self.record = ProteinRecord(
            uid="P12345",
            sequence="MKTVRQERLK" * 20,
            structures=self.structures,
            go_annotations=[]
        )
    
    def test_get_best_structure_resolution_priority(self):
        """Test that best resolution is selected among PDB structures."""
        best = self.record.get_best_structure()
        
        self.assertIsNotNone(best)
        self.assertEqual(best.structure_id, "2DEF")  # Best resolution (1.5)
        self.assertEqual(best.source, "pdb")
    
    def test_get_best_structure_coverage_filter(self):
        """Test coverage filtering (70% threshold)."""
        # Create record with structures below coverage threshold
        low_coverage_structures = [
            StructureInfo(source="pdb", structure_id="1LOW", resolution=1.0, coverage=0.6, length=200),
            StructureInfo(source="pdb", structure_id="2LOW", resolution=2.0, coverage=0.5, length=150),
            StructureInfo(source="pdb", structure_id="3OK", resolution=3.0, coverage=0.8, length=100),
        ]
        
        record = ProteinRecord(
            uid="P99999",
            sequence="MKTVRQERLK" * 10,
            structures=low_coverage_structures
        )
        
        best = record.get_best_structure()
        self.assertEqual(best.structure_id, "3OK")  # Only one passing coverage filter
    
    def test_get_best_structure_no_filter_fallback(self):
        """Test fallback to all structures if none pass coverage filter."""
        # All structures have low coverage
        low_coverage_structures = [
            StructureInfo(source="pdb", structure_id="1LOW", resolution=2.0, coverage=0.6, length=200),
            StructureInfo(source="pdb", structure_id="2LOW", resolution=1.0, coverage=0.5, length=150),
        ]
        
        record = ProteinRecord(
            uid="P99998",
            sequence="MKTVRQERLK" * 10,
            structures=low_coverage_structures
        )
        
        best = record.get_best_structure()
        self.assertEqual(best.structure_id, "2LOW")  # Best resolution despite low coverage
    
    def test_get_best_structure_pdb_over_afdb(self):
        """Test that PDB structures are preferred over AlphaFold."""
        afdb_only_structures = [
            StructureInfo(source="afdb", structure_id="AF-P11111", coverage=1.0, length=300),
        ]
        
        record = ProteinRecord(
            uid="P11111",
            sequence="MKTVRQERLK" * 15,
            structures=self.structures  # Contains both PDB and AlphaFold
        )
        
        best = record.get_best_structure()
        self.assertEqual(best.source, "pdb")  # Should prefer PDB over AlphaFold
    
    def test_get_best_structure_preferred_id(self):
        """Test that preferred_structure_id is respected."""
        self.record.preferred_structure_id = "3GHI"
        
        best = self.record.get_best_structure()
        self.assertEqual(best.structure_id, "3GHI")
    
    def test_get_best_structure_no_structures(self):
        """Test handling of protein with no structures."""
        empty_record = ProteinRecord(
            uid="P00000",
            sequence="MKTVRQERLK" * 10,
            structures=[],
            go_annotations=[]
        )
        
        best = empty_record.get_best_structure()
        self.assertIsNone(best)


class TestDatasetFiltering(unittest.TestCase):
    """Test dataset filtering functionality."""
    
    def setUp(self):
        """Set up test dataset."""
        self.dataset = ProteinDataset()
        
        # Add proteins with various structure scenarios
        proteins = [
            {
                'uid': 'P001',
                'structures': [
                    StructureInfo(source="pdb", structure_id="1ABC", resolution=2.0, coverage=0.8),
                    StructureInfo(source="pdb", structure_id="2DEF", resolution=1.5, coverage=0.9),
                ]
            },
            {
                'uid': 'P002', 
                'structures': [
                    StructureInfo(source="afdb", structure_id="AF-P002", coverage=1.0),
                ]
            },
            {
                'uid': 'P003',
                'structures': []  # No structures
            }
        ]
        
        for protein_data in proteins:
            record = ProteinRecord(
                uid=protein_data['uid'],
                sequence="MKTVRQERLK" * 10,
                structures=protein_data['structures'],
                go_annotations=[]
            )
            self.dataset.add_record(record)
    
    def test_filter_best_structures(self):
        """Test filtering dataset to best structures."""
        filtered = self.dataset.filter_best_structures()
        
        # Check that we got a new dataset
        self.assertIsInstance(filtered, ProteinDataset)
        self.assertEqual(len(filtered.records), 3)
        
        # Check P001 - should have best structure (2DEF)
        p001 = filtered.records['P001']
        self.assertEqual(len(p001.structures), 1)
        self.assertEqual(p001.structures[0].structure_id, "2DEF")
        self.assertEqual(p001.preferred_structure_id, "2DEF")
        
        # Check P002 - should have AlphaFold structure
        p002 = filtered.records['P002']
        self.assertEqual(len(p002.structures), 1)
        self.assertEqual(p002.structures[0].structure_id, "AF-P002")
        
        # Check P003 - should remain unchanged (no structures)
        p003 = filtered.records['P003']
        self.assertEqual(len(p003.structures), 0)


class TestPDBeAPIUtils(unittest.TestCase):
    """Test PDBe API utilities."""
    
    @patch('profuse.data.pdbe_utils.requests.Session.get')
    def test_get_best_structures_success(self, mock_get):
        """Test successful API response."""
        # Mock successful API response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'P12345': [
                {
                    'pdb_id': '1ABC',
                    'resolution': 2.0,
                    'coverage': {'query_coverage': 0.8},
                    'experimental_method': 'X-ray'
                }
            ]
        }
        mock_get.return_value = mock_response
        
        api_client = PDBeBestStructureAPI()
        result = api_client.get_best_structures('P12345')
        
        self.assertIsNotNone(result)
        self.assertIn('P12345', result)
        self.assertEqual(len(result['P12345']), 1)
        self.assertEqual(result['P12345'][0]['pdb_id'], '1ABC')
    
    @patch('profuse.data.pdbe_utils.requests.Session.get')
    def test_get_best_structures_not_found(self, mock_get):
        """Test 404 response handling."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response
        
        api_client = PDBeBestStructureAPI()
        result = api_client.get_best_structures('P99999')
        
        self.assertIsNone(result)
    
    def test_parse_best_structure_response(self):
        """Test parsing of API response."""
        response_data = {
            'P12345': [
                {
                    'pdb_id': '1ABC',
                    'resolution': 2.0,
                    'coverage': {'query_coverage': 0.8},
                    'start': 10,
                    'end': 200,
                    'chains': ['A']
                },
                {
                    'pdb_id': '2DEF', 
                    'resolution': 1.5,
                    'experimental_method': 'X-ray'
                }
            ]
        }
        
        structures = parse_best_structure_response(response_data, 'P12345')
        
        self.assertEqual(len(structures), 2)
        
        # Check first structure
        pdb_id1, info1 = structures[0]
        self.assertEqual(pdb_id1, '1ABC')
        self.assertEqual(info1['resolution'], 2.0)
        self.assertEqual(info1['start'], 10)
        self.assertEqual(info1['end'], 200)
        
        # Check second structure  
        pdb_id2, info2 = structures[1]
        self.assertEqual(pdb_id2, '2DEF')
        self.assertEqual(info2['resolution'], 1.5)


if __name__ == '__main__':
    # Run the tests
    unittest.main(verbosity=2)