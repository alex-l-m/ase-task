'''Script to run all molecules with TBLite'''
import csv
import pandas as pd
from rdkit.Chem.rdmolfiles import MolFromSmiles
from rdkit.Chem.rdmolops import AddHs
from rdkit.Chem.rdDistGeom import EmbedMolecule
from ase import Atoms
from ase.optimize import BFGS
from tblite.ase import TBLite

# OPERATIONS FOR TASKS
def initial_geometry(mol_id, smile):
    '''Generate initial geometry from SMILES'''
    # Convert SMILES to RDKit molecule
    molecule_nohs = MolFromSmiles(smile)
    if molecule_nohs is None:
        raise ValueError(f'MolFromSmiles returned None on {mol_id}')
    molecule = AddHs(molecule_nohs)
    # Generate 3D coordinates
    embed_status = EmbedMolecule(molecule)
    if embed_status == -1:
        raise ValueError(f'EmbedMolecule failed on {mol_id}')
    # Extract positions and atom symbols
    conf_mol = molecule.GetConformer()
    pos_mol = conf_mol.GetPositions()
    atom_mol = molecule.GetAtoms()
    atom_sym = []
    for char in atom_mol:
        atom_sym.append(char.GetSymbol())
    # Create ASE Atoms object
    atom = Atoms(atom_sym, positions=pos_mol)
    # Add identifier
    atom.info['name'] = mol_id
    return atom

def optimize_geometry(atom, setup_function):
    '''Optimize geometry using provided setup function. Modifies Atoms object
    in place.'''
    setup_function(atom)
    opt = BFGS(atom)
    opt.run(fmax=0.02)

def energy(atom, setup_function):
    '''Calculate energy using provided setup function. Returns energy value.'''
    setup_function(atom)
    return atom.get_potential_energy()

# CALCULATORS USED
def tblite_singlet_setup(atom):
    atom.calc = TBLite(multiplicity = 1)

def tblite_triplet_setup(atom):
    atom.calc = TBLite(multiplicity = 3)

# READ INPUT
intbl = pd.read_csv('smiles_energy.csv')
# id is in column mol_id, smiles is in column smiles
mol_ids = intbl['mol_id'].tolist()
smiles_strings = intbl['smiles'].tolist()

# RUN CALCULATION
outrows = []
for mol_id, smile in zip(mol_ids, smiles_strings):
    # Generate initial geometry
    atom = initial_geometry(mol_id, smile)
    # Optimize geometry in the triplet state
    optimize_geometry(atom, tblite_triplet_setup)
    # Calculate singlet-triplet gap
    e_singlet = energy(atom, tblite_singlet_setup)
    e_triplet = energy(atom, tblite_triplet_setup)
    st_gap = e_triplet - e_singlet
    # Store result
    outrow = [mol_id, st_gap]
    outrows.append(outrow)

# WRITE RESULTS
outfilename = 'example_st_gap.csv'
with open(outfilename, 'w') as f:
    header = ['mol_id', 'st_gap']
    writer = csv.writer(f)
    writer.writerow(header)
    for outrow in outrows:
        writer.writerow(outrow)
