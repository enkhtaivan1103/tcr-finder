from src.structure_sequences import (
    sequences_from_pdb, tcr_fasta, tcr_fasta_from_structure, wrap)


def atom(serial, name, resname, chain, resseq, icode=" "):
    return (f"ATOM  {serial:>5} {name:<4}{resname:>4} {chain}"
            f"{resseq:>4}{icode}"
            f"   0.000   0.000   0.000  1.00  0.00           C")


def test_one_letter_per_residue_not_per_atom():
    pdb = "\n".join([
        atom(1, " N  ", "MET", "A", 1),
        atom(2, " CA ", "MET", "A", 1),
        atom(3, " C  ", "MET", "A", 1),
        atom(4, " N  ", "LYS", "A", 2),
        atom(5, " N  ", "TRP", "B", 1),
    ])
    assert sequences_from_pdb(pdb) == {"A": "MK", "B": "W"}


def test_insertion_codes_are_separate_residues():
    pdb = "\n".join([
        atom(1, " CA ", "ALA", "A", 100),
        atom(2, " CA ", "GLY", "A", 100, "A"),
        atom(3, " CA ", "SER", "A", 100, "B"),
    ])
    assert sequences_from_pdb(pdb)["A"] == "AGS"


def test_non_standard_residues_and_other_chains_are_skipped():
    pdb = "\n".join([
        atom(1, " CA ", "ALA", "A", 1),
        atom(2, " O  ", "HOH", "A", 2),
        atom(3, " CA ", "VAL", "M", 1),       # MHC chain, not requested
    ])
    assert sequences_from_pdb(pdb) == {"A": "A"}


def test_missing_chain_is_absent_rather_than_empty():
    pdb = atom(1, " CA ", "ALA", "A", 1)
    assert "B" not in sequences_from_pdb(pdb)


def test_wrap_at_sixty_columns():
    assert wrap("A" * 130).split("\n") == ["A" * 60, "A" * 60, "A" * 10]


def test_fasta_labels_both_chains_by_locus():
    fasta = tcr_fasta("MAG", "KVW", name="CASSL")
    assert fasta == ">CASSL|TRA|3aa\nMAG\n>CASSL|TRB|3aa\nKVW\n"


def test_fasta_omits_a_chain_that_is_missing():
    assert tcr_fasta("", "KVW", name="X") == ">X|TRB|3aa\nKVW\n"
    assert tcr_fasta("", "") == ""


def test_structure_fasta_prefers_the_folded_sequences():
    pdb = atom(1, " CA ", "ALA", "A", 1)
    info = {"alpha_seq": "MAG", "beta_seq": "kvw"}
    fasta = tcr_fasta_from_structure(info, pdb, name="T")
    assert fasta == ">T|TRA|3aa\nMAG\n>T|TRB|3aa\nKVW\n"


def test_structure_fasta_falls_back_to_the_coordinates():
    pdb = "\n".join([
        atom(1, " CA ", "MET", "A", 1),
        atom(2, " CA ", "LYS", "A", 2),
        atom(3, " CA ", "TRP", "B", 1),
    ])
    fasta = tcr_fasta_from_structure({}, pdb, name="T")
    assert fasta == ">T|TRA|2aa\nMK\n>T|TRB|1aa\nW\n"


def test_structure_fasta_is_empty_when_nothing_is_available():
    assert tcr_fasta_from_structure({}, "") == ""
    assert tcr_fasta_from_structure(None, None) == ""
