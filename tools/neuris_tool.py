# one explicitly named AufenthG section - Pass only the section number, such as 18a #

import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET




BASE_URL = "https://testphase.rechtsinformationen.bund.de"
NS = {"law": "http://rechtsinformationen.bund.de/schema/norm/0.1"}


def neuris_lookup(section_number: str) -> str:

    """Fetch one AufenthG section by number, such as '18a' or '§ 18b'."""
    
    preprocessed_section = section_number.strip().removeprefix("§").split()
    section = "".join(preprocessed_section)
    section_lower_case = section.lower()


    params = urllib.parse.urlencode({"searchTerm": "AufenthG", "size": 20})

    with urllib.request.urlopen(f"{BASE_URL}/v1/legislation?{params}", timeout=15) as response:
        results = json.load(response)

    matches = [
        entry["item"]
        for entry in results["member"]
        if entry["item"].get("abbreviation") == "AufenthG"
        and entry["item"].get("legislationLegalForce") == "InForce"
    ]
    if len(matches) != 1:
        return "NeuRIS did not return a unique in-force version of the AufenthG."

    law = matches[0]
    xml_path = next(
        (
            entry["contentUrl"]
            for entry in law.get("encoding", [])
            if entry.get("encodingFormat") == "application/xml"
        ),
        None,
    )
    if xml_path is None:
        return "NeuRIS did not provide an XML download for this version."

    source_url = urllib.parse.urljoin(BASE_URL, xml_path)
    with urllib.request.urlopen(source_url, timeout=15) as response:
        root = ET.fromstring(response.read())

    for article in root.findall(".//law:article", NS):
        label = article.findtext("law:num", default="", namespaces=NS)
        number = "".join(label.strip().removeprefix("§").split()).lower()
        if number != section_lower_case:
            continue

        title = article.findtext("law:heading", default="", namespaces=NS)
        text = "\n".join(
            " ".join("".join(block.itertext()).split())
            for block in article
            if block.tag.rsplit("}", 1)[-1] not in {"num", "heading"}
        )
        return (
            f"{label} AufenthG — {title}\n\n{text}\n\n"
            f"Version: {law['legislationIdentifier']}\n"
            f"Source: {source_url}"
        )

    return f"Section § {section_lower_case} was not found in the returned AufenthG XML."
