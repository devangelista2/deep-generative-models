# An Introduction to Deep Generative Models

**Instructor:** Davide Evangelista (DISI, University of Bologna)  
**Course edition:** University of Modena and Reggio Emilia (Unimore)  
**Audience:** PhD students, with particular attention to a mathematical background  
**Duration:** 12 hours  

This edition does not assume any previous experience with neural networks for images.
After the introduction to generative modeling, two background chapters cover
trainable image maps, convolutional networks, receptive fields, multiscale
architectures, U-Nets, and conditioning. The chapters on VAEs, GANs,
diffusion, and flow matching then follow an application-oriented path, while
stating assumptions, results, and proofs explicitly.

## Course Overview

In recent years, deep generative models have become one of the most visible developments in artificial intelligence, as they can generate images, text, and other data that are often hard to tell apart from real ones. Despite their popularity, they are frequently used as black boxes, with little understanding of the principles behind their behavior.

This course is an introduction to modern deep generative models, accessible also to students with no prior experience in the field. We will cover both the theory and the practical implementation, so that students can understand these models critically and use them in their own research.

## A First Intuition: The Oracle View of $p_{gt}$

Before introducing architectures, losses, or latent variables, let us build some intuition for the central object of the whole course: the data-generating distribution $p_{gt}$. Informally, $p_{gt}$ is the unknown probabilistic law that produced the images in our dataset. If the dataset contains human faces, $p_{gt}$ is the distribution of plausible face images; if it contains natural objects, it is the distribution of plausible images of those objects.

An intuitive way to think about it is through an **oracle**: an ideal black box that receives an image $\boldsymbol{x}$ and tells us how compatible it is with the images that truly come from the world we are modeling. The answer is graded rather than a simple "real" or "fake": high values go to images that look like they belong to the dataset distribution, low values to images that are implausible, corrupted, or not representative of it.

```{figure} assets/images/Oracle.png
:width: 72%
:align: center

The oracle point of view: a deep generative model tries to approximate the hidden rule that separates highly plausible images from implausible ones.
```

This is not a rigorous definition, but it helps at the beginning. A **deep generative model** can be seen as an attempt to approximate this hidden oracle. We never observe $p_{gt}$ directly, only samples drawn from it, so the learning problem is indirect: from many such images we try to build a model that captures enough of their structure to assign high compatibility to plausible images and to generate new images that also look plausible.

## High-Probability and Low-Probability Images

The oracle view also clarifies what we mean when we say that some images have high probability under $p_{gt}$ and others have low probability.

A high-probability image need not be repeated or boring: it simply lies in a region of image space where the true distribution places substantial mass. For a face dataset, this means a face with coherent anatomy, natural texture, realistic lighting, and a globally consistent structure. For an object dataset, it means an image whose shape, color, viewpoint, and texture fit the visual regularities of the dataset.

A low-probability image is not impossible in a mathematical sense, just very unlikely under the true data-generating process. Random static is low probability, and so are images with scrambled geometry, unnatural color artifacts, broken object structure, duplicated eyes, smeared boundaries, or severe distortions. These are the kinds of images that typically appear when a generative model has not yet learned the data distribution well.

```{figure} assets/images/Sampling.png
:width: 78%
:align: center

An intuitive picture of sampling from $p_{gt}$: high-probability regions correspond to visually coherent images, while low-probability regions correspond to implausible or corrupted ones.
```

With this picture, sampling from a generative model is easy to describe. When a model generates an image, we want it to sample from a distribution close to $p_{gt}$, that is, to put most of its sampling mass where the oracle would answer strongly positively. A bad model samples too often from low-probability regions; a good one concentrates its samples in high-probability regions while still preserving diversity.

## Why This View Matters for the Rest of the Course

All the model families we will study can be read through this lens. Variational autoencoders learn a structured probabilistic mechanism that reproduces the high-probability regions of the data. GANs train a generator whose samples are hard to distinguish from true samples. Diffusion models learn to move noisy images progressively back toward regions of higher probability, and flow matching learns a transport rule that pushes simple randomness onto the target distribution.

Although these methods look very different mathematically, they all address the same question: **how can we learn a model whose samples look as if they were drawn from the true but unknown distribution $p_{gt}$?**

## Learning Objectives

By the end of the course, students will:

- Understand the fundamental concepts underlying deep generative modeling  
- Gain in-depth knowledge of key generative model families, including:
  - Variational Autoencoders (VAEs)
  - Generative Adversarial Networks (GANs)
  - Diffusion Models
  - Flow Matching Models
- Be able to implement these models independently  
- Learn how to integrate generative models into their research workflows  
- Have the background needed to explore the scientific literature in the field further  

## Course Structure

The course balances theory and practice, going from foundational concepts to state-of-the-art generative modeling techniques. Each lecture combines theoretical explanations with hands-on laboratory sessions, where students experiment directly with the models discussed and see how they behave in practice.

In the first part, we introduce the probabilistic and mathematical foundations of generative modeling, with particular attention to latent variable models and likelihood-based approaches. These ideas are then specialized and extended for each model family.

The following lectures focus on the major classes of deep generative models for image generation: Variational Autoencoders, Generative Adversarial Networks, Diffusion Models, and Flow Matching Models. For each, we discuss the theoretical principles, the training procedures, and the main practical difficulties. The laboratory sessions mirror the theory, guiding students through the implementation and encouraging experimentation.

Throughout the course we will discuss how these models work, but also their limitations, their assumptions, and how to use them appropriately in research. If time allows, we will also look at selected applications, in particular inverse problems such as super-resolution, image colorization, and deblurring.

## Teaching Progression

The opening chapter introduces generative modeling and is shared with the Bologna
edition. It is followed by the two imaging-network background chapters and then
by the probabilistic and latent-variable foundations. The main sequence covers
variational autoencoders, adversarial learning, discrete and continuous
diffusion, and flow matching, each developed through its mathematical
construction and a corresponding implementation.

## Prerequisites

The course is open to PhD students from a wide range of disciplines, including computer science, engineering, mathematics, and related fields. No prior knowledge of deep generative models is required.

Basic familiarity with machine learning, linear algebra, and probability theory is recommended, since these topics are used throughout the course. Some prior exposure to deep learning, for example standard neural network architectures and training procedures, may help but is not strictly necessary.

On the practical side, students should have basic programming experience in Python. In the laboratory sessions we implement models with modern deep learning frameworks, so students should be comfortable reading and modifying code.

## Assessment

Assessment arrangements for the Unimore edition will be announced separately.

## Course Page

[Open the Unimore course edition](https://devangelista2.github.io/deep-generative-models/Unimore/).
