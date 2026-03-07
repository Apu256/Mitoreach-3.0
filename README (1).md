---
title: MitoReach
emoji: 🧬
colorFrom: blue
colorTo: green
sdk: docker
app_file: app.py
pinned: false
---

# MitoReach 3.0

**Structural physics-based mtDNA base editor design tool**

MitoReach predicts the best spacer designs for mitochondrial DNA base editing by modeling the 3D structural accessibility between the TALE arm and split DddA deaminase.

## Features
- Physics-based SASD scoring from cryo-EM structures (9jo8 + 9ky4)
- Empirical editing window model (G1397 split, validated from literature)
- Supports DddA11, DddA6, and WT variants
- Kim and Voytas scaffold profiles (Voytas 63aa default — Ekker Lab standard)
- Zebrafish, human, and mouse mtDNA genomes built-in
- Spacer lengths L=13–16 bp sweep

## Usage
Enter a mitochondrial DNA position → select organism, variant, and scaffold → run sweep.

## Developed by
Ekker Lab, UT Austin — Dell Pediatric Research Institute
