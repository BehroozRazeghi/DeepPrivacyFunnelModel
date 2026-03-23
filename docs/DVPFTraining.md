# Deep Variational DisPF training algorithm associated with DisPF-MI (P1)

The deep variational PF models are trained via a six-step alternating block coordinate descent process. 



## Step 1: Train the Encoder, Utility Decoder, Uncertainty Decoder

<br>

$$
\large
\mathop{\max}_{\boldsymbol{\phi}, \boldsymbol{\theta}, \boldsymbol{\xi}} \; \mathbb{E}_{P_{\mathsf{D}}(\mathbf{X})} \left[ \mathbb{E}_{P_{\boldsymbol{\phi}} (\mathbf{Z} \mid \mathbf{X})} \left[ \log P_{\boldsymbol{\theta}} (\mathbf{X} \! \mid \! \mathbf{Z} ) \right]  \right]
-  \alpha \; \mathbb{E}_{P_{\mathbf{S}, \mathbf{X}}} \left[  \mathbb{E}_{P_{\boldsymbol{\phi}} \left( \mathbf{Z} \mid \mathbf{X} \right) } \left[ \log P_{\boldsymbol{\xi}}  \left( \mathbf{S} \! \mid \! \mathbf{Z} \right) \right] \right]
$$

<br>

![DVPF-P1-step1](./figs/DVPF_P1_step1.png)



## Step 2: Train the Latent Space Discriminator

<br>

$$
\large
\mathop{\min}_{\boldsymbol{\eta}}  \quad   \mathbb{E}_{P_{\mathsf{D}}(\mathbf{X})} \left[ \, \mathbb{E}_{P_{\boldsymbol{\phi}}(\mathbf{Z} \mid \mathbf{X})} \left[ - \log D_{\boldsymbol{\eta}} (\mathbf{Z}) \right] \, \right] + \mathbb{E}_{Q_{\boldsymbol{\psi}} (\mathbf{Z})} \left[ \, - \log (1 - D_{\boldsymbol{\eta}} (\mathbf{Z})) \, \right]
$$

<br>

![DVPF-P1-step2](./figs/DVPF_P1_step2.png)



## Step 3: Train the Encoder and Prior Distribution Generator Adversarially

<br>

$$
\large
\mathop{\max}_{\boldsymbol{\phi}, \boldsymbol{\psi}}  \quad   \mathbb{E}_{P_{\mathsf{D}}(\mathbf{X})} \left[ \, \mathbb{E}_{P_{\boldsymbol{\phi}}(\mathbf{Z} \mid \mathbf{X})} \left[ - \log D_{\boldsymbol{\eta}} (\mathbf{Z}) \right] \, \right] + \mathbb{E}_{Q_{\boldsymbol{\psi}} (\mathbf{Z})} \left[ \, - \log (1 - D_{\boldsymbol{\eta}} (\mathbf{Z})) \, \right]
$$

<br>

![DVPF-P1-step3](./figs/DVPF_P1_step3.png)



## Step 4: Train the Utility Output Space Discriminator

<br>

$$
\large
\mathop{\min}_{\boldsymbol{\omega}}  \quad  \mathbb{E}_{P_{\mathsf{D}}(\mathbf{X})} \left[ \, - \log D_{\boldsymbol{\omega}} (\mathbf{X})  \, \right] + \mathbb{E}_{Q_{\boldsymbol{\psi}} (\mathbf{Z})} \left[ \, - \log \left( 1 - D_{\boldsymbol{\omega}} ( \, g_{\boldsymbol{\theta}}(\mathbf{Z} ) \, ) \right) \, \right]
$$

<br>

![DVPF-P1-step4](./figs/DVPF_P1_step4.png)




## Step 5: Train the Prior Distribution Generator, Utility Decoder, and Uncertainty Decoder Adversarially

<br>

$$
\large
\mathop{\max}_{\boldsymbol{\psi}, \boldsymbol{\theta}, \boldsymbol{\xi}}  \quad  \mathbb{E}_{Q_{\boldsymbol{\psi}} (\mathbf{Z})} \left[ \, - \log \left( 1 - D_{\boldsymbol{\omega}} ( \, g_{\boldsymbol{\theta}}(\mathbf{Z} ) \, ) \right) \, \right] + 
    \mathbb{E}_{Q_{\boldsymbol{\psi}} (\mathbf{Z})} \left[ \, - \log \left( 1 - D_{\boldsymbol{\tau}} ( \, g_{\boldsymbol{\xi}}(\mathbf{Z} ) \, ) \right) \, \right]
$$

<br>

![DVPF-P1-step5](./figs/DVPF_P1_step5.png)




## Step 6: Train Uncertainty Output Space Discriminator

<br>

$$
\large
\mathop{\min}_{\boldsymbol{\tau}}  \,  \mathbb{E}_{P_{\mathbf{S}}} \left[ - \log D_{\boldsymbol{\tau}} (\mathbf{S}) \right] + \mathbb{E}_{Q_{\boldsymbol{\psi}} (\mathbf{Z})} \left[ - \log \left( 1 - D_{\boldsymbol{\tau}} ( g_{\boldsymbol{\xi}}(\mathbf{Z} ) ) \right) \right]
$$

<br>

![DVPF-P1-step6](./figs/DVPF_P1_step6.png)
