import uproot
import awkward as ak
import numpy as np
import h5py
from pathlib import Path
import argparse

def convert_root_to_hdf5(root_file_path, output_h5_path, branches=None):
    '''convert a ROOT file to HDF5 format'''
    # default branches to extract if none are provided
    if branches is None:
        branches = [
            'lep_charge', 'lep_pt', 'lep_eta', 'lep_phi', 'lep_E',
            'lep_type', 'lep_isTightID', 'lep_ptcone30', 'lep_etcone20',
            'lep_z0', 'lep_tracksigd0pvunbiased',  # Impact parameters
            'lep_n',  # Number of leptons
            'trigE', 'trigM',  # Triggers
            'mcWeight', 'runNumber', 'eventNumber', 'channelNumber',
            'scaleFactor_PILEUP', 'scaleFactor_ELE', 'scaleFactor_MUON',
            'scaleFactor_LepTRIGGER', 'met_et', 'met_phi', 'SumWeights'
        ]
    
    print(f"Converting {root_file_path} to {output_h5_path}...")
    
    try:
        with uproot.open(root_file_path) as file:
            tree = file['mini;1']
            extracted_data = tree.arrays(branches, library='ak')
            
            num_events = len(extracted_data)
            fixed_lepton_count = 4
            
            # Sort leptons by energy (descending) before processing
            lep_energy = extracted_data['lep_E']
            # Get indices that would sort by energy (descending)
            sort_indices = ak.argsort(lep_energy, ascending=False)
            
            processed_data = {}
            
            # Convert each branch to fixed-shape NumPy array
            for branch_name in branches:
                ak_array = extracted_data[branch_name]
                is_jagged = ak_array.ndim > 1
                
                if is_jagged:
                    # Sort the lepton arrays by energy before padding
                    sorted_array = ak_array[sort_indices]
                    # Pad jagged arrays to fixed length
                    padded = ak.fill_none(ak.pad_none(sorted_array, fixed_lepton_count, clip=True), 0)
                    processed_data[branch_name] = ak.to_numpy(padded)
                else:
                    # Repeat scalar values 4 times per event
                    repeated = np.repeat(ak.to_numpy(ak_array), fixed_lepton_count).reshape(num_events, fixed_lepton_count)
                    processed_data[branch_name] = repeated
            
            # Write to HDF5 file
            with h5py.File(output_h5_path, 'w') as h5file:
                for key, array in processed_data.items():
                    h5file.create_dataset(key, data=array, compression="gzip", compression_opts=4)
                
                h5file.attrs['num_events'] = num_events
                h5file.attrs['source_file'] = str(root_file_path)
            
            print(f"Successfully converted to {output_h5_path} with {num_events} events.")
    
    except Exception as e:
        print(f"Error processing data: {e}")
        raise

def convert_all_files(indir, outdir, pattern="*.root"):
    indir = Path(indir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    root_files = sorted(indir.glob(pattern))
    
    if not root_files:
        print(f"No ROOT files found matching '{pattern}' in {indir}")
        return
    
    print(f"Found {len(root_files)} ROOT files to convert\n")
    
    for root_file in root_files:
        # Create output filename
        output_name = root_file.stem.replace('.', '_') + '.h5'
        output_path = outdir / output_name
        
        convert_root_to_hdf5(root_file, output_path)
        print()

def main():
    parser = argparse.ArgumentParser(description='Convert ROOT files to HDF5 format')
    parser.add_argument('indir', type=str, help='Directory containing ROOT files')
    parser.add_argument('-o', '--outdir', type=str, default='h5_data', help='Output directory for HDF5 files (default: h5_data)')
    parser.add_argument('-p', '--pattern', type=str, default='*.root', help='File pattern to match (default: *.root)')    
    
    args = parser.parse_args()
    
    convert_all_files(args.indir, args.outdir, args.pattern)

if __name__ == '__main__':
    main()