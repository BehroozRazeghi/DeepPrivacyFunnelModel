# Deep Privacy Funnel Model: From a Discriminative to a Generative Approach with an Application to Face Recognition

This repository houses the official PyTorch implementation of our mansucript titled "Deep Privacy Funnel Model: From a Discriminative to a Generative Approach with an Application to Face Recognition". 

## Overview
In this study, we apply the information-theoretic Privacy Funnel (PF) model to the domain of face recognition, developing a novel method for privacy-preserving representation learning within an end-to-end training framework. Our approach addresses the trade-off between obfuscation and utility in data protection, quantified through logarithmic loss, also known as self-information loss. This research provides a foundational exploration into the integration of information-theoretic privacy principles with representation learning, focusing specifically on the face recognition systems. We particularly highlight the adaptability of our framework with recent advancements in face recognition networks, such as AdaFace and ArcFace. In addition, we introduce the Generative Privacy Funnel (GenPF) model, a paradigm that extends beyond the traditional scope of the PF model, referred to as the Discriminative Privacy Funnel (DisPF). This GenPF model brings new perspectives on data generation methods with estimation-theoretic and information-theoretic privacy guarantees. Complementing these developments, we also present the deep variational PF (DVPF) model. This model proposes a tractable variational bound for measuring information leakage, enhancing the understanding of privacy preservation challenges in deep representation learning. The DVPF model, associated with both DisPF and GenPF models, sheds light on connections with various generative models such as Variational Autoencoders (VAEs), Generative Adversarial Networks (GANs), and Diffusion models.

## Key Contributions

* **Overview of Data Privacy Paradigm**
* **First Study of Privacy Funnel Analysis in Face Recognition Systems**
* **Proposition of the Generative Privacy Funnel Model**
* **Introduction of the Deep Variational Privacy Funnel Model**
* **Versatile Data Processing Capabilities**


## General Diagrams

<p align="center">
  <img src="docs/figs/DisGenPF.png" alt="DisGenPF">
</p>


## Training Architectures

<p align="center">
  <img src="docs/figs/TrainingArchitectures.png" alt="TrainingArchitectures">
</p>


## Learn More

* [Documentation](https://gitlab.idiap.ch/biometric/deep-variational-privacy-funnel/-/blob/master/docs/README.md)
* [Training Algorithm](https://gitlab.idiap.ch/biometric/deep-variational-privacy-funnel/-/blob/master/docs/DVPFTraining.md)
* [Paper](https://arxiv.org/pdf/2404.02696)


## Setup

Follow the steps below to set up the project locally:

1. **Clone the Repository:**
    ```bash
    git clone --recurse-submodules https://gitlab.idiap.ch/biometric/deep-variational-privacy-funnel
    ```

2. **Navigate to Project Directory:**
    ```bash
    cd deep-variational-privacy-funnel.dvpf
    ```

3. **Install Dependencies:**
    ```bash
    conda/mamba/micromamba env create -f environment.yml
    conda activate dvpf
    ```


## Contributing

We welcome contributions! If you're interested in enhancing features, fixing bugs, or proposing updates, kindly follow the steps:

    1. Fork the project.
    2. Create your feature branch (git checkout -b feature/NewFeature).
    3. Commit your changes (git commit -am 'Add NewFeature').
    4. Push to the branch (git push origin feature/NewFeature).
    5. Open a pull request.


## Contact

For inquiries or collaboration proposals, please contact [Behrooz Razeghi](mailto:behrooz.razeghi@gmail.com).

## Citation
Please cite our work if you find it useful in your research:

```bibtex
@article{razeghi2026dpfm,
  title={Deep Privacy Funnel Model: From a Discriminative to a Generative Approach with an Application to Face Recognition},
  author={Razeghi, Behrooz and Rahimi, Parsa and Marcel, Sébastien},
  journal={},
  year={2026}
}
```

## License
Please see the LICENSE file. 

## Acknowledgments
This research is based upon work conducted in the project SAFER and supported by the Hasler Foundation under the Responsible AI program.

We also thank the authors of [AdaFace](https://github.com/mk-minchul/AdaFace) and [ArcFace](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch) for their amazing work.

## Version History

* 1.0
    * Initial Release
