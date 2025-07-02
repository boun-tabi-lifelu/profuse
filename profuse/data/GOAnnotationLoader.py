import pandas as pd
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class GOAnnotationLoader:
    """
    Class to load Gene Ontology (GO) annotations from different file formats.

    Supported formats:
        - "cafa5": CAFA5-style tab-separated file
        - "pdbch": PDB-chain format file

    Attributes:
        format (str): Format of the input file.
        path (str): Path to the input file.
        data (dict): Parsed GO annotation data.
        report_stats (bool): Whether to log statistical summaries.
    """

    def __init__(self, format, path, report_stats=False):
        """
        Initialize the GOAnnotationLoader.

        Args:
            format (str): Format of the input file ("cafa5" or "pdbch").
            path (str): File path to the annotation data.
            report_stats (bool, optional): If True, logs statistics of GO annotations.

        Raises:
            ValueError: If the format is not supported.
        """
        self.format = format.lower()
        self.path = path
        supported_formats = ["cafa5", "pdbch"]
        self.data = {}
        self.report_stats = report_stats

        if self.format not in supported_formats:
            logger.error(f"Unsupported format: '{self.format}'. Supported formats: {supported_formats}")
            raise ValueError(f"Unsupported format: '{self.format}'. Supported formats: {supported_formats}")

        self.parse()

    def parse(self):
        """
        Parse the input GO annotation file and populate self.data.

        Depending on the file format, this method reads and processes the file differently.
        Also logs optional statistics if report_stats is True.

        Raises:
            FileNotFoundError: If the file is not found.
            Exception: For unexpected errors during parsing.
        """
        try:
            logger.info(f"Started parsing file: {self.path}")

            if self.format == "cafa5":
                df = pd.read_csv(filepath_or_buffer=self.path, sep='\t')

                if self.report_stats:
                    logger.info("Starting computation of GO term counts per protein and protein counts per GO term...")

                    num_of_terms_per_protein_aspect = (
                        df.groupby(['EntryID', 'aspect'])['term']
                        .nunique()
                        .unstack(fill_value=0)
                    )

                    num_of_proteins_per_term = df.groupby('term')['EntryID'].nunique()

                    summary1 = num_of_terms_per_protein_aspect.describe().round(2)
                    summary2 = num_of_proteins_per_term.describe().round(2)

                    logger.info("Computed unique GO terms per protein per aspect; resulting stats:\n%s\n", summary1)
                    logger.info("Computed unique proteins per GO term; resulting stats:\n%s\n", summary2)
                    logger.info("Summary statistics generated for terms per protein and proteins per term")

                groupped = df.groupby(['EntryID', 'aspect'])['term'].apply(list)
                self.data = groupped.unstack(fill_value=[]).to_dict(orient='index')

            elif self.format == "pdbch":
                counter = 0
                with open(self.path, 'r') as file:
                    for line in file:
                        if line.startswith("### PDB-chain"):
                            break
                        counter += 1

                df = pd.read_csv(filepath_or_buffer=self.path, sep='\t', skiprows=counter)
                df = df.rename(columns={"### PDB-chain": "EntryID",
                                        "GO-terms (molecular_function)": "MFO",
                                        "GO-terms (biological_process)": "BPO",
                                        "GO-terms (cellular_component)": "CCO"})

                if self.report_stats:
                    logger.info("Starting computation of GO term counts per protein and protein counts per GO term...")

                    long_df = df.melt(id_vars=['EntryID'], var_name='aspect', value_name='term')
                    long_df.dropna(subset=['term'], inplace=True)
                    long_df['term'] = long_df['term'].astype(str)
                    long_df = long_df.assign(term=long_df['term'].str.split(',')).explode('term')
                    long_df['term'] = long_df['term'].str.strip()
                    long_df = long_df[['EntryID', 'term', 'aspect']]

                    num_of_terms_per_protein_aspect = (
                        long_df.groupby(['EntryID', 'aspect'])['term']
                        .nunique()
                        .unstack(fill_value=0)
                    )

                    num_of_proteins_per_term = long_df.groupby('term')['EntryID'].nunique()

                    summary1 = num_of_terms_per_protein_aspect.describe().round(2)
                    summary2 = num_of_proteins_per_term.describe().round(2)

                    logger.info("Computed unique GO terms per protein per aspect; resulting stats:\n%s\n", summary1)
                    logger.info("Computed unique proteins per GO term; resulting stats:\n%s\n", summary2)
                    logger.info("Summary statistics generated for terms per protein and proteins per term.")

                for _, row in df.iterrows():
                    key = row["EntryID"]
                    self.data[key] = {
                        "BPO": row["BPO"].split(','),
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

    def get_specific_go_terms(self, protein_id, aspect):
        """
        Retrieve GO terms for a specific aspect of a given protein.

        Args:
            protein_id (str): Protein identifier.
            aspect (str): GO aspect ("MFO", "BPO", or "CCO").

        Returns:
            list or None: List of GO terms for the aspect, or None if not found.

        Raises:
            ValueError: If aspect is not one of the supported values.
        """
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

    def get_all_terms(self, protein_id):
        """
        Retrieve all GO terms across all aspects for a given protein.

        Args:
            protein_id (str): Protein identifier.

        Returns:
            dict or None: Dictionary of GO terms by aspect, or None if not found.
        """
        if protein_id not in self.data:
            logger.info(f"Protein ID: {protein_id} is not found")
            return None

        result = self.data[protein_id]

        logger.info(f"There are {len(result['BPO']) + len(result['CCO']) + len(result['MFO'])} GO terms for all aspects")
        logger.info(f"There are {len(result['BPO'])} GO terms for aspect BPO")
        logger.info(f"There are {len(result['CCO'])} GO terms for aspect CCO")
        logger.info(f"There are {len(result['MFO'])} GO terms for aspect MFO")

        return result

    def get_total_ids(self):
        """
        Get the total number of protein IDs parsed from the file.

        Returns:
            int: Total number of unique protein IDs.
        """
        return len(self.data)
    
    def get_number_of_go_terms(self, protein_id, aspect):
        """
        Get the number of GO terms for a given protein and aspect.

        Args:
            protein_id (str): Protein identifier.
            aspect (str): GO aspect, must be one of 'MFO', 'BPO', or 'CCO'.

        Returns:
            int or None: Number of GO terms for the aspect, or None if protein not found.

        Raises:
            ValueError: If aspect is not one of the supported categories.
        """
        valid_aspects = {"MFO", "BPO", "CCO"}

        if aspect not in valid_aspects:
            raise ValueError(f"Unsupported aspect: '{aspect}'. Supported aspects: {valid_aspects}")

        if protein_id not in self.data:
            logger.info(f"Protein ID: {protein_id} is not found")
            return None

        result = self.data[protein_id][aspect]

        if len(result) == 0:
            logger.info(f"There is no GO term for aspect '{aspect}'")
        else:
            logger.info(f"There are {len(result)} GO terms for aspect '{aspect}'")

        return len(result)
