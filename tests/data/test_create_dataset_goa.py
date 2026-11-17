"""create-dataset from a GOA release, restricted to a protein list, with sequences from a FASTA file
(the profuse-cafa6 setup), on a stand-in GAF file (no network)."""

import gzip
from pathlib import Path
from unittest.mock import patch

from profuse.create_dataset import DatasetCreationRequest, create_dataset_from_request
from profuse.data.downloaders import GOADownloader


def _gaf(db_id, go_id, evidence, aspect, reference="PMID:1", with_from=""):
    cols = ["UniProtKB", db_id, "SYM", "", go_id, reference, evidence, with_from, aspect,
            "name", "", "protein", "taxon:9606", "20250101", "UniProt", "", ""]
    return "\t".join(cols) + "\n"


def test_goa_dataset_with_protein_ids_and_fasta_sequences(tmp_path):
    data_dir = tmp_path / "data"
    goa_dir = data_dir / "raw" / "goa" / "release_2026-04-30"
    goa_dir.mkdir(parents=True)
    raw = goa_dir / "goa_uniprot_all-2026-04-30.gaf.gz"
    with gzip.open(raw, "wt") as handle:
        handle.write("!gaf-version: 2.2\n")
        handle.write(_gaf("P00001", "GO:0003824", "IDA", "F"))
        handle.write(_gaf("P00001", "GO:0005737", "IEA", "C", "GO_REF:0000044", "UniProtKB-SubCell:SL-0086"))
        handle.write(_gaf("P00002", "GO:0008150", "HDA", "P"))
        handle.write(_gaf("P00003", "GO:0005737", "ISS", "C"))  # not experimental
        handle.write(_gaf("Q99999", "GO:0003824", "EXP", "F"))  # not in the protein list
        handle.write("ComplexPortal\tCPX-1\tX\t\tGO:0003824\tPMID:1\tIDA\t\tF\tn\t\tcomplex\ttaxon:9606\t2025\tX\t\t\n")

    ids = tmp_path / "superset.txt"
    ids.write_text("P00001\nP00002\nP00003\n")
    fasta = tmp_path / "Superset_Sequences.fasta"
    fasta.write_text(">P00001\t9606\nMKONE\n>P00002\t9606\nMKTWO\n>P00003\t9606\nMKTHREE\n")

    request = DatasetCreationRequest(
        name="cafa6_t2",
        output_dir=data_dir,
        goa_version="2026-04-30",
        evidence_codes=["EXP", "IDA", "HDA"],
        seq_sources=[str(fasta)],
        protein_ids_file=ids,
        propagate_go=False,
    )
    with patch.object(GOADownloader, "_download_raw", return_value=raw), \
            patch("profuse.data.downloaders.UniProtRestAPIDownloader") as rest:
        result = create_dataset_from_request(request)

    rest.assert_not_called()  # every listed protein got its sequence from the FASTA file
    records = result.dataset.records
    assert set(records) == {"P00001", "P00002"}
    assert records["P00001"].sequence == "MKONE"
    assert records["P00002"].sequence == "MKTWO"
    assert [(a.term_id, a.evidence_code) for a in records["P00001"].go_annotations] == [("GO:0003824", ["IDA"])]
    assert [a.aspect for a in records["P00002"].go_annotations] == ["BPO"]
    # the streamed pre-filter is kept next to the raw file and holds only UniProtKB lines with the codes
    filtered = goa_dir / "goa_uniprot_all-2026-04-30_filtered_by_EXP_IDA_HDA.gaf"
    assert filtered.read_text().count("\n") == 3
    assert not filtered.with_name(filtered.name + ".part").exists()
