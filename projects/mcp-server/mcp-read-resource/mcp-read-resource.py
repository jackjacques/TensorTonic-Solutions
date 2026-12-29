def read_mcp_resource(uri: str, resources: dict) -> dict:
    """
    Returns found and a contents list of zero or one resource dictionaries.
    """
    found = True
    contents = []
    text = ""
    mimeType = ""
    if uri not in resources:
        found = False
    else :
        contents.append({})
        for keys, values in resources.items():
            if uri in keys :
                for i in values : 
                    contents[0][i] = values[i]
                contents[0]["uri"] = uri
    return {"found" : found, "contents" : contents}