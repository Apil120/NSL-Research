# NSL Recognition

This project investigates CNN-based Nepali Sign Language character recognition through the implementation and evaluation of deep learning architectures. It aims to explore potential improvements in model performance, generalization, and recognition accuracy using an existing NSL dataset and research.

[Dataset](https://huggingface.co/datasets/Birat-Poudel/Nepali-Sign-Language-Character-Dataset)

## Setup

To run the project locally, follow the following steps
1) Clone the repo
    ```bash
        git clone https://github.com/Apil120/NSL-Research
    ```

2) Install requirements
    ```bash
        python3 -m venv .venv
    ```
    Activate the venv
    - In windows:
    ```bash
        .\.venv\Scripts\activate
    ```
    - In Linux/Mac:
    ```bash
        source .venv/bin/activate
    ```
    Install requirements:
    ```bash
        pip install -r requirements.txt
    ```

3) Download the dataset


    _Note: Ensure that you have installed the requirements before running the command below:_
    ```bash
        hf download Birat-Poudel/Nepali-Sign-Language-Character-Dataset --repo-type dataset --local-dir dataset/                            
    ```

4) Setting up Pre-commit hook:
    This repo has a pre-commit hook. To set it up run the following commands in order:
    
    ```bash
        pip install pre-commit
    ```

    ```bash
        pre-commit install
    ```
## License
This project uses the MIT License. 