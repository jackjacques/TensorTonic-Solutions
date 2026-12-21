def validate_tool_arguments(arguments: dict, input_schema: dict) -> dict:
    """
    Returns valid plus the missing, unknown and invalid_types name lists.
    """
    output = {}
    valid = True
    missing = []
    unknown = []
    invalid_types = []
    if input_schema["required"] == None:
        required = []
    if input_schema["properties"] == None:
        input_schema["properties"]={}
    required = input_schema.get("required")
    for i in required:
        if not i in arguments : 
            missing.append(i)
    for prop in arguments:
        if prop not in input_schema["properties"]:
            unknown.append(prop)
            continue
        if isinstance(arguments[prop], (str, int, float, bool, dict, list)):
            type_requirement= input_schema["properties"][prop]["type"]
        TYPE = {"string": str, "object": dict, "number":(int, float), "boolean": bool, "array": list}
        if type_requirement == "number" and isinstance(arguments[prop], bool):
            invalid_types.append(prop)
        if isinstance(arguments[prop], TYPE[type_requirement]) :
            continue
        else : 
            invalid_types.append(prop)
    return {
        "valid" : not (missing or unknown or invalid_types),
        "unknown" : unknown,
        "missing" : missing,
        "invalid_types" : invalid_types
    }
    