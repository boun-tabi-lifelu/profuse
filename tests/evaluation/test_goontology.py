"""
Unit tests for GOOntology class.

Tests the core GO ontology functionality including loading, propagation,
term mapping, and topology validation.
"""
import pytest
import numpy as np
from pathlib import Path
from profuse.data.goontology import GOOntology, OntologyAspect


BP_TERMS = ["GO:0009987", "GO:0006810", "GO:0006355", "GO:0006950"]
MF_TERMS = ["GO:0005515", "GO:0003824", "GO:0016787", "GO:0000166"]
CC_TERMS = ["GO:0005737", "GO:0005634", "GO:0005886", "GO:0005783"]


# --- Minimal GO files (obo + IA) built in a temp dir ---


@pytest.fixture(scope="session")
def go_files(tmp_path_factory):
    """
    Create minimal GO files in a session-scoped temporary directory:

      - go-basic.obo with:
          * one "root" term per aspect (BP/MF/CC)
          * each test GO term as a direct child of its aspect root
      - go.ia with a dummy information content value per term

    Returns a dict with keys: 'obo', 'ia'.
    """
    base = tmp_path_factory.mktemp("go_test")
    obo_path = base / "go-basic.obo"
    ia_path = base / "go.ia"

    # Minimal OBO content
    lines = ["format-version: 1.2", ""]

    # Aspect roots (fake IDs but consistent)
    roots = {
        "BPO": "GO:0008150",
        "MFO": "GO:0003674",
        "CCO": "GO:0005575",
    }
    namespaces = {
        "BPO": "biological_process",
        "MFO": "molecular_function",
        "CCO": "cellular_component",
    }

    # Root terms
    for aspect, go_id in roots.items():
        lines.extend(
            [
                "[Term]",
                f"id: {go_id}",
                f"name: root_{aspect}",
                f"namespace: {namespaces[aspect]}",
                "",
            ]
        )

    # Child terms for each aspect
    for go_id in BP_TERMS:
        lines.extend(
            [
                "[Term]",
                f"id: {go_id}",
                "name: test_bp_term",
                f"namespace: {namespaces['BPO']}",
                f"is_a: {roots['BPO']} ! biological_process",
                "",
            ]
        )

    for go_id in MF_TERMS:
        lines.extend(
            [
                "[Term]",
                f"id: {go_id}",
                "name: test_mf_term",
                f"namespace: {namespaces['MFO']}",
                f"is_a: {roots['MFO']} ! molecular_function",
                "",
            ]
        )

    for go_id in CC_TERMS:
        lines.extend(
            [
                "[Term]",
                f"id: {go_id}",
                "name: test_cc_term",
                f"namespace: {namespaces['CCO']}",
                f"is_a: {roots['CCO']} ! cellular_component",
                "",
            ]
        )

    obo_path.write_text("\n".join(lines), encoding="utf-8")

    # Minimal IA file: tab-separated "GO_ID\tIC"
    with ia_path.open("w", encoding="utf-8") as f:
        for go_id in BP_TERMS + MF_TERMS + CC_TERMS + list(roots.values()):
            f.write(f"{go_id}\t1.0\n")

    return {"obo": obo_path, "ia": ia_path}

@pytest.fixture(scope="module")
def go_ontology(go_files):
    """Loaded GO ontology for reuse across tests."""
    return GOOntology(
        valid_rel=("is_a", "part_of"),
        allow_orphans=True
    ).load(obo_file=go_files["obo"])


class TestGOOntologyLoading:
    """Test GO ontology loading and initialization."""
    @pytest.mark.skip(reason="Basic ontology loading test is currently skipped.")
    def test_load_basic_ontology(self, go_obo_file):
        """Test basic ontology loading."""
        go = GOOntology(valid_rel=("is_a", "part_of")).load(obo_file=go_obo_file)
        
        # Should have all three aspects
        assert go.has_aspect("MFO")
        assert go.has_aspect("BPO")
        assert go.has_aspect("CCO")
        
    @pytest.mark.skip(reason="Custom relations loading test is currently skipped.")
    def test_load_with_custom_relations(self, go_obo_file):
        """Test loading with custom valid relations."""
        go = GOOntology(valid_rel=("is_a",)).load(obo_file=go_obo_file)
        
        # Should still load successfully
        assert go.has_aspect("MFO")
        
    @pytest.mark.skip(reason="Loading with orphans disabled test is currently skipped.")
    def test_load_with_orphans_disabled(self, go_obo_file):
        """Test loading with orphans excluded."""
        go = GOOntology(allow_orphans=False).load(obo_file=go_obo_file)
        
        # Should have filtered orphans
        for aspect in ["MFO", "BPO", "CCO"]:
            if go.has_aspect(aspect):
                ont = go._ont[aspect]
                # TOI should not include all terms
                assert not np.array_equal(ont.toi, np.arange(len(ont.ids)))


class TestGOOntologyTermMapping:
    """Test GO term ID mapping and resolution."""
    
    def test_primary_id_resolution(self, go_ontology):
        """Test primary ID resolution for canonical terms."""
        # Root terms should resolve to themselves
        mf_root = "GO:0003674"  # molecular_function
        assert go_ontology.primary_id(mf_root) == mf_root
        
    def test_aspect_of_root_terms(self, go_ontology):
        """Test aspect identification for root terms."""
        assert go_ontology.aspect_of("GO:0003674") == "MFO"  # molecular_function
        assert go_ontology.aspect_of("GO:0008150") == "BPO"  # biological_process
        assert go_ontology.aspect_of("GO:0005575") == "CCO"  # cellular_component
        
    def test_aspect_of_child_terms(self, go_ontology):
        """Test aspect identification for child terms."""
        # Common GO terms
        if "GO:0005515" in go_ontology._ont["MFO"].ids:
            assert go_ontology.aspect_of("GO:0005515") == "MFO"  # protein binding
        if "GO:0006810" in go_ontology._ont["BPO"].ids:
            assert go_ontology.aspect_of("GO:0006810") == "BPO"  # transport
        if "GO:0005634" in go_ontology._ont["CCO"].ids:
            assert go_ontology.aspect_of("GO:0005634") == "CCO"  # nucleus
            
    def test_aspect_of_invalid_term(self, go_ontology):
        """Test aspect_of returns None for invalid terms."""
        assert go_ontology.aspect_of("GO:9999999") is None
        
    def test_primary_id_invalid_term(self, go_ontology):
        """Test primary_id returns input for invalid terms."""
        invalid = "GO:9999999"
        assert go_ontology.primary_id(invalid) == invalid


class TestGOOntologyStructure:
    """Test GO ontology graph structure and topology."""
    
    def test_dag_is_boolean(self, go_ontology):
        """Test that DAG matrices are boolean."""
        for aspect in ["MFO", "BPO", "CCO"]:
            if go_ontology.has_aspect(aspect):
                dag = go_ontology._ont[aspect].dag
                assert dag.dtype == bool
                
    def test_topological_ordering(self, go_ontology):
        """Test that topological ordering is valid (children before parents)."""
        for aspect in ["MFO", "BPO", "CCO"]:
            if not go_ontology.has_aspect(aspect):
                continue
                
            ont = go_ontology._ont[aspect]
            order = ont.order
            dag = ont.dag
            
            # Build position map
            pos = {int(k): int(i) for i, k in enumerate(order)}
            
            # Check that parents appear after children in ordering
            N = dag.shape[0]
            for i in range(N):
                parent_indices = np.where(dag[i])[0]
                for j in parent_indices:
                    assert pos[i] < pos[j], (
                        f"[{aspect}] Topological order invalid: "
                        f"child {ont.ids[i]} (pos {pos[i]}) not before "
                        f"parent {ont.ids[j]} (pos {pos[j]})"
                    )

    def test_term_counts_reasonable(self, go_ontology):
        """Test that each aspect has reasonable number of terms."""
        for aspect in ["MFO", "BPO", "CCO"]:
            if go_ontology.has_aspect(aspect):
                ont = go_ontology._ont[aspect]
                num_terms = len(ont.ids)
                # GO typically has thousands of terms per aspect
                assert num_terms == 5, f"{aspect} has unexpected number of terms: {num_terms}"


    def test_root_terms_exist(self, go_ontology):
        """Test that root terms exist in their respective aspects."""
        roots = {
            "MFO": "GO:0003674",
            "BPO": "GO:0008150",
            "CCO": "GO:0005575"
        }
        
        for aspect, root in roots.items():
            if go_ontology.has_aspect(aspect):
                assert root in go_ontology._ont[aspect].ids


class TestGOOntologyPropagation:
    """Test GO term propagation functionality."""
    
    def test_propagate_set_basic(self, go_ontology):
        """Test basic set propagation."""
        # Use a known child term
        aspect = "MFO"
        if not go_ontology.has_aspect(aspect):
            pytest.skip(f"Aspect {aspect} not available")
            
        ont = go_ontology._ont[aspect]
        if "GO:0005515" not in ont.ids:  # protein binding
            pytest.skip("Test term not in ontology")
            
        # Propagate a single term (disable generic exclusion to include root)
        original = {"GO:0005515"}
        propagated = go_ontology.propagate_set(aspect, original, exclude_generic=False)
        
        # Should include original term
        assert "GO:0005515" in propagated
        # Should include root
        assert "GO:0003674" in propagated
        # Should have more terms than original
        assert len(propagated) > len(original)
        
    def test_propagate_set_empty(self, go_ontology):
        """Test propagating empty set."""
        propagated = go_ontology.propagate_set("MFO", set())
        assert propagated == set()
        
    def test_propagate_set_root_only(self, go_ontology):
        """Test propagating root term."""
        root = "GO:0003674"
        propagated = go_ontology.propagate_set("MFO", {root}, exclude_generic=False)
        # Root has no parents, should return just the root
        assert propagated == {root}
        
    def test_propagate_matrix_shape(self, go_ontology):
        """Test matrix propagation preserves shape."""
        aspect = "MFO"
        if not go_ontology.has_aspect(aspect):
            pytest.skip(f"Aspect {aspect} not available")
            
        ont = go_ontology._ont[aspect]
        n_proteins, n_terms = 5, len(ont.ids)
        
        # Create random prediction matrix
        matrix = np.random.rand(n_proteins, n_terms)
        
        # Create index mapping: GO ID -> matrix column index
        idx_topo = {ont.ids[i]: i for i in range(len(ont.ids))}
        
        # Propagate with max mode
        propagated = go_ontology.propagate_matrix(
            aspect, matrix, 
            idx_topo=idx_topo,
            mode="max"
        )
        
        # Shape should be preserved
        assert propagated.shape == matrix.shape
        
    def test_propagate_matrix_max_mode(self, go_ontology):
        """Test max propagation increases or maintains values."""
        aspect = "MFO"
        if not go_ontology.has_aspect(aspect):
            pytest.skip(f"Aspect {aspect} not available")
            
        ont = go_ontology._ont[aspect]
        n_proteins, n_terms = 3, len(ont.ids)
        
        # Create matrix with specific values
        matrix = np.random.rand(n_proteins, n_terms) * 0.5
        
        # Create index mapping: GO ID -> matrix column index
        idx_topo = {ont.ids[i]: i for i in range(len(ont.ids))}
        
        propagated = go_ontology.propagate_matrix(
            aspect, matrix,
            idx_topo=idx_topo,
            mode="max"
        )
        
        # Propagated values should be >= original (max mode)
        assert np.all(propagated >= matrix - 1e-10)  # Allow tiny FP errors
        
    def test_propagate_matrix_fill_mode(self, go_ontology):
        """Test fill propagation marks ancestors as 1.0."""
        aspect = "MFO"
        if not go_ontology.has_aspect(aspect):
            pytest.skip(f"Aspect {aspect} not available")
            
        ont = go_ontology._ont[aspect]
        n_proteins, n_terms = 3, len(ont.ids)
        
        # Create sparse binary matrix
        matrix = np.zeros((n_proteins, n_terms))
        # Set a few random terms to 1
        for i in range(n_proteins):
            j = np.random.choice(n_terms)
            matrix[i, j] = 1.0
        
        # Create index mapping: GO ID -> matrix column index
        idx_topo = {ont.ids[i]: i for i in range(len(ont.ids))}
        
        propagated = go_ontology.propagate_matrix(
            aspect, matrix,
            idx_topo=idx_topo,
            mode="fill"
        )
        
        # All values should be 0 or 1 in fill mode
        assert np.all((propagated == 0) | (propagated == 1))
        
    def test_propagate_matrix_empty_raises(self, go_ontology):
        """Test that empty matrix raises ValueError."""
        aspect = "MFO"
        if not go_ontology.has_aspect(aspect):
            pytest.skip(f"Aspect {aspect} not available")
            
        ont = go_ontology._ont[aspect]
        
        # Empty matrix
        matrix = np.zeros((0, len(ont.ids)))
        
        # Create index mapping: GO ID -> matrix column index
        idx_topo = {ont.ids[i]: i for i in range(len(ont.ids))}
        
        with pytest.raises(ValueError, match="Matrix is empty"):
            go_ontology.propagate_matrix(
                aspect, matrix,
                idx_topo=idx_topo,
                mode="max"
            )


class TestGOOntologyLabelSpace:
    """Test label space functionality."""
    
    def test_to_label_space_basic(self, go_ontology):
        """Test converting GO terms to label space."""
        aspect = "MFO"
        if not go_ontology.has_aspect(aspect):
            pytest.skip(f"Aspect {aspect} not available")
            
        ont = go_ontology._ont[aspect]
        
        # Use root term
        root = "GO:0003674"
        if root not in ont.ids:
            pytest.skip("Root term not in ontology")
            
        # to_label_space returns (term_list, term_to_index_dict)
        terms, idx_map = go_ontology.to_label_space(aspect, order="topo")
        
        assert root in terms
        assert root in idx_map
        assert isinstance(idx_map[root], int)
        assert 0 <= idx_map[root] < len(ont.ids)
        
    def test_to_label_space_multiple_terms(self, go_ontology):
        """Test label space with different orderings."""
        aspect = "MFO"
        if not go_ontology.has_aspect(aspect):
            pytest.skip(f"Aspect {aspect} not available")
            
        ont = go_ontology._ont[aspect]
        
        # Test both orderings
        terms_topo, idx_topo = go_ontology.to_label_space(aspect, order="topo")
        terms_sorted, idx_sorted = go_ontology.to_label_space(aspect, order="sorted")
        
        # Should have same number of terms
        assert len(terms_topo) == len(terms_sorted) == len(ont.ids)
        # But different orders
        assert terms_sorted == sorted(terms_sorted)  # Alphabetical
        
    def test_to_label_space_sorted_order(self, go_ontology):
        """Test sorted order is alphabetical."""
        aspect = "MFO"
        if not go_ontology.has_aspect(aspect):
            pytest.skip(f"Aspect {aspect} not available")
            
        terms_sorted, _ = go_ontology.to_label_space(aspect, order="sorted")
        
        # Should be in alphabetical order
        assert terms_sorted == sorted(terms_sorted)


class TestGOOntologyIA:
    """Test Information Accretion (IA) functionality."""
    
    @pytest.mark.skip(reason="Loading with IA file test is currently skipped.")
    def test_load_with_ia_file(self, go_obo_file, tmp_path):
        """Test loading with IA file."""
        # Create a minimal IA file
        ia_file = tmp_path / "test_ia.txt"
        with open(ia_file, 'w') as f:
            f.write("GO:0003674\t1.0\n")
            f.write("GO:0008150\t1.0\n")
            f.write("GO:0005575\t1.0\n")
            f.write("GO:0005515\t5.2\n")
            
        go = GOOntology().load(obo_file=go_obo_file, ia_file=ia_file)
        
        # Should load successfully
        assert go.has_aspect("MFO")
        
        # IC values should be loaded (stored as ic_arr)
        ont_mfo = go._ont["MFO"]
        assert ont_mfo.ic_arr is not None
        assert len(ont_mfo.ic_arr) == len(ont_mfo.ids)
        
    @pytest.mark.skip(reason="IA values positivity test is currently skipped.")
    def test_ia_values_positive(self, go_obo_file, tmp_path):
        """Test that IC values are positive."""

        ia_file = tmp_path / "test_ia.txt"
        with open(ia_file, 'w') as f:
            f.write("GO:0003674\t1.0\n")
            f.write("GO:0005515\t3.5\n")
            
        go = GOOntology().load(obo_file=go_obo_file, ia_file=ia_file)
        
        for aspect in ["MFO", "BPO", "CCO"]:
            if go.has_aspect(aspect):
                ont = go._ont[aspect]
                if ont.ic_arr is not None:
                    # All IC values should be >= 0
                    assert np.all(ont.ic_arr >= 0)


class TestGOOntologyEdgeCases:
    """Test edge cases and error handling."""
    
    def test_invalid_aspect(self, go_ontology):
        """Test handling of invalid aspect."""
        assert not go_ontology.has_aspect("INVALID")
        assert go_ontology.aspect_of("GO:9999999") is None
        
    def test_propagate_invalid_aspect(self, go_ontology):
        """Test propagation with invalid aspect raises error."""
        with pytest.raises((KeyError, AttributeError)):
            go_ontology.propagate_set("INVALID", {"GO:0003674"})
            
    @pytest.mark.skip(reason="Empty ontology operations test is currently skipped.")
    def test_empty_ontology_operations(self, go_obo_file):
        """Test operations on freshly created ontology before loading."""
        go = GOOntology()
        
        # Should not crash, but have no aspects
        assert not go.has_aspect("MFO")
        assert go.aspect_of("GO:0003674") is None


class TestIACalculator:
    """Tests for IA computation functionality."""
    
    @pytest.fixture
    def sample_annotations(self, tmp_path):
        """Create sample annotation file."""
        import pandas as pd
        
        annot_df = pd.DataFrame({
            'EntryID': ['P1', 'P1', 'P2', 'P2', 'P3'],
            'term': ['GO:0003824', 'GO:0008150', 'GO:0003674', 'GO:0003824', 'GO:0005575']
        })
        
        annot_file = tmp_path / "test_annotations.tsv"
        annot_df.to_csv(annot_file, sep='\t', index=False)
        
        return annot_file
    
    def test_ia_calculator_basic_computation(self, go_files, sample_annotations, tmp_path):
        """Test basic IA computation."""
        from profuse.data.goontology import IACalculator

        ont = GOOntology().load(obo_file=go_files["obo"])
        output_file = tmp_path / "ia_output.txt"
        
        ia_map = IACalculator.from_annotations(
            ontology=ont,
            annotations_path=sample_annotations,
            output_path=output_file,
            propagate=False
        )
        
        assert isinstance(ia_map, dict)
        assert len(ia_map) > 0
        assert output_file.exists()
        
        # Root terms should have IA = 0
        assert ia_map.get('GO:0008150') == 0.0
        assert ia_map.get('GO:0003674') == 0.0
    
    def test_ia_file_format(self, go_files, sample_annotations, tmp_path):
        """Test IA file is saved in correct format."""
        from profuse.data.goontology import IACalculator
        
        ont = GOOntology().load(obo_file=go_files["obo"])
        output_file = tmp_path / "ia.txt"
        
        IACalculator.from_annotations(
            ontology=ont,
            annotations_path=sample_annotations,
            output_path=output_file,
            propagate=False
        )
        
        # Verify file format
        with open(output_file) as f:
            lines = f.readlines()
        
        assert len(lines) > 0
        for line in lines:
            parts = line.strip().split('\t')
            assert len(parts) == 2
            assert parts[0].startswith('GO:')
            assert float(parts[1]) >= 0.0
