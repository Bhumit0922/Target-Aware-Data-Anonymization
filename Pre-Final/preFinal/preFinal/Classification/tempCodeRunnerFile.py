file_path = "./Train.csv"
    df = pd.read_csv(file_path, sep=",")
    qids = [
        "ID",
        "Gender",
        "Ever_Married",
        "Age",
        "Graduated",
        "Profession",
        "Work_Experience",
        "Family_Size",
    ]
    sensitive_attrs = ["Spending_Score"]
    contextual_attrs = ["Var_1"]
    label = "Segmentation"
    L = 1
    K_values = [2, 5, 10, 15, 20, 25, 50]