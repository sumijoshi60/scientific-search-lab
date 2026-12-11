"""Reuse the established 50-query quality/timing harness with the new engine."""
from postgres_dataset import REPORT
from streamlit_database_index_engine import DatabaseIndexSearch
import verify_postgres_storage as harness


if __name__=='__main__':
    # This only selects the subject under test and a separate output directory.
    # Expected rankings, metric definitions and the original harness stay unchanged.
    harness.PostgresPipeline=DatabaseIndexSearch
    harness.OUT=REPORT
    harness.main()
