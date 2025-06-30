import pandas as pd
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class GOAnnotationLoader:
    def __init__(self, format, path):
        self.format = format.lower()
        self.path = path
        supported_formats = ["cafa5","pdbch"]
        self.data = {}

        if self.format not in supported_formats:
            logger.error(f"Unsupported format: '{self.format}'. Supported formats: {supported_formats}")
            raise ValueError(f"Unsupported format: '{self.format}'. Supported formats: {supported_formats}")
        
        self.parse()

    # main parser function
    def parse(self):
        try: 
            logger.info(f"Started parsing file: {self.path}")

            if self.format == "cafa5":
                df = pd.read_csv(filepath_or_buffer=self.path, sep='\t')
                groupped = df.groupby(['EntryID', 'aspect'])['term'].apply(list)
                self.data = groupped.unstack(fill_value=[]).to_dict(orient='index') # convert to dictionary
    
            elif self.format == "pdbch":
                counter = 0
                with open(self.path, 'r') as file:
                    for line in file: # find the line
                        if line.startswith("### PDB-chain"):
                            break
                        counter += 1
                
                
                df = pd.read_csv(filepath_or_buffer=self.path, sep='\t', skiprows=counter)
                df = df.rename(columns={"### PDB-chain": "PDB-chain",
                                        "GO-terms (molecular_function)": "MFO",
                                        "GO-terms (biological_process)": "BPO",
                                        "GO-terms (cellular_component)": "CCO"})
                for _, row in df.iterrows(): # csv to list conversion and renaming
                    key = row["PDB-chain"]
                    self.data[key] = {
                        "BPO": row["BPO"].split(','),  # csv string to list
                        "CCO": row["CCO"].split(','),
                        "MFO": row["MFO"].split(',')
                    }
            
            logger.info(f"File is successfully parsed: {self.path}")
            logger.info(f"{len(self.data)} protein IDs found total in the file.")

        except FileNotFoundError:
            logger.error(f"Error: File not found: {self.path}")
            raise

        except Exception as e:
            logger.error(f"Unexpected error occurred: {e}")
            raise

        
    # aspect specific, returns list of go terms
    def get_specific_goterms(self, protein_id, aspect):

        supported_aspects = ["MFO", "BPO", "CCO"]

        if aspect not in supported_aspects:
            logger.error(f"Unsupported aspect: '{aspect}'. Supported formats: {supported_aspects}")
            raise ValueError(f"Unsupported aspect: '{aspect}'. Supported formats: {supported_aspects}")

        if protein_id not in self.data:
            logger.info(f"Protein ID: {protein_id} is not found")
            return None

        result = self.data[protein_id][aspect]

        if len(result) == 0:
            logger.info(f"There is no GO term for aspect {aspect}")
        
        logger.info(f"There are {len(result)} GO terms for aspect {aspect}")

        return result
    
    # all aspects returns dictionary
    def get_allterms(self, protein_id):

        if protein_id not in self.data:
            logger.info(f"Protein ID: {protein_id} is not found")
            return None
        
        result = self.data[protein_id]

        logger.info(f"There are {len(result['BPO']) + len(result['CCO']) + len(result['MFO'])} GO terms for all aspects")
        logger.info(f"There are {len(result['BPO'])} GO terms for aspect BPO")
        logger.info(f"There are {len(result['CCO'])} GO terms for aspect CCO")
        logger.info(f"There are {len(result['MFO'])} GO terms for aspect MFO")

        return result
    
    def get_total_IDs(self):

        return len(self.data) 
    
    def get_numberOf_MFO(self, protein_id):

        if protein_id not in self.data:
            logger.info(f"Protein ID: {protein_id} is not found")
            return None

        result = self.data[protein_id]["MFO"]

        if len(result) == 0:
            logger.info(f"There is no GO term for aspect {'MFO'}")
        
        logger.info(f"There are {len(result)} GO terms for aspect {'MFO'}")

        return len(result)
    
    def get_numberOf_BPO(self, protein_id):

        if protein_id not in self.data:
            logger.info(f"Protein ID: {protein_id} is not found")
            return None

        result = self.data[protein_id]["BPO"]

        if len(result) == 0:
            logger.info(f"There is no GO term for aspect {'BPO'}")
        
        logger.info(f"There are {len(result)} GO terms for aspect {'BPO'}")

        return len(result)
    
    def get_numberOf_CCO(self, protein_id):

        if protein_id not in self.data:
            logger.info(f"Protein ID: {protein_id} is not found")
            return None

        result = self.data[protein_id]["CCO"]

        if len(result) == 0:
            logger.info(f"There is no GO term for aspect {'CCO'}")
        
        logger.info(f"There are {len(result)} GO terms for aspect {'CCO'}")

        return len(result)
