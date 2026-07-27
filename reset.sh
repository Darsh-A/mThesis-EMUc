#!/bin/bash

if [ -f results/SVM_lists_expo6_NSN5_Ndim4.npy ]; then
    rm -f results/SVM_lists_expo6_NSN5_Ndim4.npy
fi

if [ -f results/CV2_pred_*.npy ]; then
    rm -f results/CV2_pred_*.npy
fi

if [ -f results/XFe_m_Train_expo6_NSN5.dat ]; then
    rm -f results/XFe_m_Train_expo6_NSN5.dat
fi