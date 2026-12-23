import re

PART_A_ARTIFACT_ID = re.compile(r"(?:A|SERVICE)[1-9][0-9]*")
PUBLIC_EXPERIMENT_ID_PATTERN = r"^(?:A|B|SERVICE)[1-9][0-9]*$"
