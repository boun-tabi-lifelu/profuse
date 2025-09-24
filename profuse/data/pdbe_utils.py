"""
Utilities for interacting with PDBe API to get best structure mappings for UniProt IDs.

This module provides functions to query the PDBe API for best structure mappings,
which helps address the issue of redundant and fragmented PDB structure retrieval.
"""

import logging
import requests
from typing import Dict, List, Optional, Union, Tuple
from pathlib import Path
import time

logger = logging.getLogger(__name__)


class PDBeBestStructureAPI:
    """
    Client for querying PDBe API to get best structure mappings.
    """
    
    def __init__(self):
        self.base_url = "https://www.ebi.ac.uk/pdbe/api/mappings"
        self.session = requests.Session()
        # Set reasonable timeout and headers
        self.session.headers.update({
            'User-Agent': 'profuse-library/0.1.0'
        })
        self.timeout = 30
        self.request_delay = 0.1  # Be respectful to the API
        
    def get_best_structures(self, uniprot_id: str) -> Optional[Dict]:
        """
        Get best structures for a UniProt ID from PDBe API.
        
        Args:
            uniprot_id (str): UniProt accession ID
            
        Returns:
            Optional[Dict]: Best structure mappings or None if not found/error
        """
        url = f"{self.base_url}/best_structures/{uniprot_id}"
        
        try:
            logger.debug(f"Querying PDBe API for UniProt ID: {uniprot_id}")
            response = self.session.get(url, timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                logger.debug(f"Successfully retrieved best structures for {uniprot_id}")
                return data
            elif response.status_code == 404:
                logger.debug(f"No best structures found for {uniprot_id}")
                return None
            else:
                logger.warning(f"PDBe API returned status {response.status_code} for {uniprot_id}")
                return None
                
        except requests.RequestException as e:
            logger.error(f"Error querying PDBe API for {uniprot_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error querying PDBe API for {uniprot_id}: {e}")
            return None
        finally:
            # Be respectful to the API
            time.sleep(self.request_delay)
    
    def get_best_structures_batch(self, uniprot_ids: List[str]) -> Dict[str, Optional[Dict]]:
        """
        Get best structures for multiple UniProt IDs.
        
        Args:
            uniprot_ids (List[str]): List of UniProt accession IDs
            
        Returns:
            Dict[str, Optional[Dict]]: Mapping from UniProt ID to best structure data
        """
        results = {}
        
        logger.info(f"Querying PDBe API for {len(uniprot_ids)} UniProt IDs")
        
        for i, uniprot_id in enumerate(uniprot_ids):
            if i % 100 == 0:
                logger.info(f"Processed {i}/{len(uniprot_ids)} UniProt IDs")
                
            results[uniprot_id] = self.get_best_structures(uniprot_id)
            
        logger.info(f"Completed querying PDBe API for {len(uniprot_ids)} UniProt IDs")
        return results


def parse_best_structure_response(response_data: Dict, uniprot_id: str) -> List[Tuple[str, Dict]]:
    """
    Parse PDBe best structures API response to extract structure information.
    
    Args:
        response_data (Dict): Response from PDBe best_structures API
        uniprot_id (str): UniProt ID for context
        
    Returns:
        List[Tuple[str, Dict]]: List of (pdb_id, structure_info) tuples
    """
    structures = []
    
    try:
        if uniprot_id not in response_data:
            logger.debug(f"No data found for {uniprot_id} in response")
            return structures
            
        uniprot_data = response_data[uniprot_id]
        
        for pdb_entry in uniprot_data:
            pdb_id = pdb_entry.get('pdb_id')
            if not pdb_id:
                continue
                
            # Extract relevant structure information
            structure_info = {
                'pdb_id': pdb_id,
                'chains': pdb_entry.get('chains', []),
                'coverage': pdb_entry.get('coverage', {}),
                'resolution': pdb_entry.get('resolution'),
                'experimental_method': pdb_entry.get('experimental_method'),
                'start': pdb_entry.get('start'),
                'end': pdb_entry.get('end'),
            }
            
            structures.append((pdb_id, structure_info))
            
    except Exception as e:
        logger.error(f"Error parsing best structure response for {uniprot_id}: {e}")
        
    return structures


def get_pdb_ids_from_best_structures(uniprot_id: str, api_client: Optional[PDBeBestStructureAPI] = None) -> List[str]:
    """
    Get PDB IDs from best structures endpoint for a UniProt ID.
    
    Args:
        uniprot_id (str): UniProt accession ID
        api_client (Optional[PDBeBestStructureAPI]): API client instance
        
    Returns:
        List[str]: List of PDB IDs from best structures
    """
    if api_client is None:
        api_client = PDBeBestStructureAPI()
        
    response_data = api_client.get_best_structures(uniprot_id)
    if not response_data:
        return []
        
    structures = parse_best_structure_response(response_data, uniprot_id)
    return [pdb_id for pdb_id, _ in structures]


def compare_structure_retrieval_strategies(uniprot_ids: List[str], 
                                         current_pdb_mappings: Dict[str, List[str]], 
                                         api_client: Optional[PDBeBestStructureAPI] = None) -> Dict:
    """
    Compare different structure retrieval strategies.
    
    Args:
        uniprot_ids (List[str]): List of UniProt IDs to compare
        current_pdb_mappings (Dict[str, List[str]]): Current PDB mappings per UniProt ID
        api_client (Optional[PDBeBestStructureAPI]): API client instance
        
    Returns:
        Dict: Comparison results
    """
    if api_client is None:
        api_client = PDBeBestStructureAPI()
    
    comparison_results = {
        'summary': {},
        'per_protein': {}
    }
    
    total_current_structures = 0
    total_best_structures = 0
    proteins_with_current = 0
    proteins_with_best = 0
    
    for uniprot_id in uniprot_ids:
        current_pdbs = current_pdb_mappings.get(uniprot_id, [])
        best_pdbs = get_pdb_ids_from_best_structures(uniprot_id, api_client)
        
        if current_pdbs:
            proteins_with_current += 1
            total_current_structures += len(current_pdbs)
            
        if best_pdbs:
            proteins_with_best += 1
            total_best_structures += len(best_pdbs)
        
        comparison_results['per_protein'][uniprot_id] = {
            'current_strategy': {
                'pdb_count': len(current_pdbs),
                'pdb_ids': current_pdbs
            },
            'best_structures_strategy': {
                'pdb_count': len(best_pdbs),
                'pdb_ids': best_pdbs
            },
            'overlap': list(set(current_pdbs) & set(best_pdbs)),
            'current_only': list(set(current_pdbs) - set(best_pdbs)),
            'best_only': list(set(best_pdbs) - set(current_pdbs))
        }
    
    comparison_results['summary'] = {
        'total_proteins': len(uniprot_ids),
        'proteins_with_current_structures': proteins_with_current,
        'proteins_with_best_structures': proteins_with_best,
        'avg_structures_per_protein_current': total_current_structures / max(proteins_with_current, 1),
        'avg_structures_per_protein_best': total_best_structures / max(proteins_with_best, 1),
        'total_structures_current': total_current_structures,
        'total_structures_best': total_best_structures
    }
    
    return comparison_results