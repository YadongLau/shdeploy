import SHDeployEncryption
import sys


def encrypt_file(base64_data: str) -> str:
    """文件加密"""
    outbase64_data, _ = SHDeployEncryption.encrypt(base64_data)
    return outbase64_data


if __name__ == "__main__":
    model_path = "compile_commands.json"
    with open(model_path, "rb") as f1:
        f1_data = f1.read()
    encrypted_params, key = SHDeployEncryption.encrypt(f1_data)
    f1.close()
    with open("config.shconfig", "w") as f2:
        f2.write(encrypted_params)
    f2.close()
    print(encrypted_params)
    with open("config.shconfig", "r") as f3:
        f3_data = f3.read()
    f3.close()
    res = SHDeployEncryption.decrypt(f3_data)
    print(res)
