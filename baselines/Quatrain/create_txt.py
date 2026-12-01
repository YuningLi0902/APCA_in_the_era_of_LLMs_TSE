from QuatrainModel import QuatrainModel

if __name__ == '__main__':
    method = QuatrainModel("tmp", "clean_d4j12_bug_report.json", "patch_message_lin2022tosem.pkl",
                           "/home/downloads/models/models--bert-large-cased-wwm",
                           valid_data_file="../../datasets/10_group_division/Lin2022TOSEM/patch_path_test_group_0.pkl",
                           train_data_file="../../datasets/10_group_division/Lin2022TOSEM/patch_path_train_group_0.pkl")
    method.GetQuatrainTXT()
