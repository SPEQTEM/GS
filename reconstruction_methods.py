"""Iterative phase-retrieval reconstruction methods.

Collected from the notebook "Experimental data analysis-Clean.ipynb".

Four reconstruction algorithms:
    - Marchesini        : saddle-point / hybrid input-output with support constraint
    - Fienup_IO         : Fienup input-output with feedback parameter beta
    - Gerchberg_Saxton  : classic alternating projections (error reduction)
    - GPS_algorithm     : Gradient Pursuit (Miao group) with OSS-style smoothing

Requires: numpy, numba, pyfftw.
"""

import os

import numpy as np
import pyfftw
from numba import jit, prange, complex64, float32


# ---------------------------------------------------------------------------
# FFT utilities (pyFFTW, all CPU threads)
# ---------------------------------------------------------------------------

def fft(img):
    fftw = pyfftw.builders.fft2(img, threads=os.cpu_count())
    return fftw()


def ifft(img):
    ifftw = pyfftw.builders.ifft2(img, threads=os.cpu_count())
    return ifftw()


def fft_m(img):
    fftw = pyfftw.builders.fft2(np.fft.fftshift(img), threads=os.cpu_count())
    img_fft = np.fft.ifftshift(fftw())
    return img_fft


def ifft_m(img):
    ifftw = pyfftw.builders.ifft2(np.fft.ifftshift(img), threads=os.cpu_count())
    img_fft = np.fft.fftshift(ifftw())
    return img_fft


# ---------------------------------------------------------------------------
# Numba-jitted numerical helpers
# ---------------------------------------------------------------------------

@jit(float32[:, :](float32[:, :], float32, float32, float32), nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Gauss(img, sig, x0, y0):
    sigma = sig**2
    N = 0
    for m in prange(img.shape[0]):
        for n in prange(img.shape[1]):
            img[m, n] = np.exp(-0.5*((m-x0)**2+(n-y0)**2)/sigma)
            N += img[m, n]**2
    N = np.sqrt(N)
    for m in prange(img.shape[0]):
        for n in prange(img.shape[1]):
            img[m, n] /= N
    return img


@jit([float32[:](complex64[:, :]), float32[:](float32[:, :])], nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Center(img):
    xres = 0
    yres = 0
    T = 0
    for m in prange(img.shape[0]):
        for n in prange(img.shape[1]):
            A = np.abs(img[m, n])
            xres += A*m
            yres += A*n
            T += A
    return np.asarray([xres/T, yres/T], dtype='float32')


@jit([float32(complex64[:, :]), float32(float32[:, :])], nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Norm(img):
    res = 0
    for m in prange(img.shape[0]):
        for n in prange(img.shape[1]):
            res += np.abs(img[m, n])**2
    return np.sqrt(np.real(res))


@jit([float32[:, :](float32[:, :], float32), complex64[:, :](complex64[:, :], float32)], nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Mult_by_const(img, N):
    for m in prange(img.shape[0]):
        for n in prange(img.shape[1]):
            img[m, n] = img[m, n]*N
    return img


@jit([complex64[:, :](complex64[:, :], complex64[:, :], float32[:, :]), float32[:, :](float32[:, :], float32[:, :], float32[:, :])], nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Mult(res, img, img2):
    for m in prange(img.shape[0]):
        for n in prange(img.shape[1]):
            res[m, n] = img[m, n]*img2[m, n]
    return res


@jit(complex64[:, :](complex64[:, :], complex64[:, :], complex64[:, :]), nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Subtract(res, img, img2):
    for m in prange(img.shape[0]):
        for n in prange(img.shape[1]):
            res[m, n] = img[m, n]-img2[m, n]
    return res


@jit(complex64[:, :](complex64[:, :], float32[:, :], float32[:, :]), nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Build_WF(WF, Module, Phase):
    for m in prange(WF.shape[0]):
        for n in prange(WF.shape[1]):
            WF[m, n] = Module[m, n]*np.exp(1j*Phase[m, n])
    return WF


@jit(complex64[:, :](complex64[:, :], float32[:, :]), nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Update_WF(WF, Module):
    for m in prange(WF.shape[0]):
        for n in prange(WF.shape[1]):
            WF[m, n] = Module[m, n]*np.exp(1j*np.angle(WF[m, n]))
    return WF


@jit([float32(complex64[:, :], float32[:, :]), float32(float32[:, :], float32[:, :])], nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Error(WF, Module):
    res = 0
    for m in prange(WF.shape[0]):
        for n in prange(WF.shape[1]):
            res += (np.abs(WF[m, n])-Module[m, n])**2
    return np.sqrt(res)


@jit(complex64[:, :](complex64[:, :], complex64[:, :], complex64[:, :], float32, float32), nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Update_Complex_Field(Field, D_Field_S, D_Field_AS, alpha, beta):
    for m in prange(Field.shape[0]):
        for n in prange(Field.shape[1]):
            Field[m, n] = Field[m, n] + D_Field_S[m, n]*alpha + D_Field_AS[m, n]*beta
    return Field


@jit(complex64[:, :](complex64[:, :], complex64[:, :], complex64[:, :], float32[:, :]), nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Delta_WF(Delta_WF, Input, Output, Module1):
    for m in prange(Input.shape[0]):
        for n in prange(Input.shape[1]):
            Delta_WF[m, n] = Module1[m, n]*Output[m, n]/np.abs(Output[m, n]) - Output[m, n]
            Delta_WF[m, n] += Module1[m, n]*Output[m, n]/np.abs(Output[m, n]) - Module1[m, n]*Input[m, n]/np.abs(Input[m, n])
    return Delta_WF


@jit(complex64[:, :](complex64[:, :], complex64[:, :], float32), nopython=True, nogil=True, parallel=True, cache=True, fastmath=True)
def Update_Input(Input, Delta_WF, beta):
    for m in prange(Input.shape[0]):
        for n in prange(Input.shape[1]):
            Input[m, n] = Input[m, n]+beta*Delta_WF[m, n]
    return Input


# ---------------------------------------------------------------------------
# Marchesini (saddle-point / hybrid input-output with support constraint)
# ---------------------------------------------------------------------------

def Projector(Field, Module):
    Field = fft(Field)
    ERR = Error(Field, Module)
    Field = Update_WF(Field, Module)
    Field = ifft(Field)
    return Field, ERR


def Marchesini(Module_IN, Support_IN, Phase=None, threshold=0.1, beta=0.9, N_iter=1000, Update_rate=100, GS=False, Sim_num=1):

    # Normalise and rescale the inputs
    Cntr = Center(Module_IN.astype('float32'))
    Module = np.fft.ifftshift(Module_IN.astype('float32'))
    N = Norm(Module)
    Module = Mult_by_const(Module, Module.shape[0]/N)

    Support = np.fft.fftshift(Support_IN.astype('float32'))
    N = Support.max()
    Support = Mult_by_const(Support, 1/N)
    AntiSupport = 1-Support

    # Initialise WF
    Field = np.empty_like(Module, dtype='complex64')
    D_Field_S = np.empty_like(Module, dtype='complex64')
    D_Field_AS = np.empty_like(Module, dtype='complex64')
    Module_G = np.empty_like(Module, dtype='float32')

    if Phase is not None:
        Field = Build_WF(Field, Support, np.fft.fftshift(Phase).astype('float32'))
    else:
        Field = Build_WF(Field, Support, np.angle(ifft(Module*np.exp(1j*np.pi*np.random.rand(*Module.shape)))).astype('float32'))

    # Normalise WF
    N = Norm(Field)
    Field = Mult_by_const(Field, 1/N)

    # Initialise Gaussian
    Sigma = Module.shape[0]/32
    G = np.empty_like(Module, dtype='float32')
    G = np.fft.fftshift(Gauss(G, Sigma, *Cntr))
    Module_G = Mult(Module_G, Module, G)
    Sigma_step = (1.5*Module.shape[0]-Sigma)/(N_iter+1)*Update_rate

    ErrList = []
    Tau = np.asarray([1, beta])

    for Ni in range(N_iter):

        # Step 1: compute Delta Field Steps
        NewField, ERR = Projector(Field, Module_G)

        D_Field_S = Subtract(D_Field_S, NewField, Field)
        D_Field_S = Mult(D_Field_S, D_Field_S, Support)

        D_Field_AS = Mult(D_Field_AS, NewField, AntiSupport)
        D_Field_AS = Mult_by_const(D_Field_AS, -1)

        # Step 2: update the field
        Field = Update_Complex_Field(Field, D_Field_S, D_Field_AS, *Tau)

        if (Ni+1) % Update_rate == 0:
            ERR /= Module.shape[0]
            ErrList.append(ERR)
            print('Iteration = {:d}  Error = {:.4f} '.format(Ni+1, ErrList[-1]), end='\r')
            if ERR < (threshold*(Ni+1)/N_iter):
                break
            Sigma += Sigma_step
            G = np.fft.fftshift(Gauss(G, Sigma, *Cntr))
            Module_G = Mult(Module_G, Module, G)

    if GS:
        for i in range(500):
            Update_WF(Field, Support)
            Field, ERR = Projector(Field, Module)
            ERR /= Module.shape[0]
            ErrList.append(ERR)

    Field *= Support

    return Field, ErrList


# ---------------------------------------------------------------------------
# Fienup input-output
# ---------------------------------------------------------------------------

def Fienup_IO(M1, M2, beta=0.9, Phase=None, N_iter=1000, Sim_num=1):

    # Normalise and rescale the inputs
    M1 = np.fft.ifftshift(M1.astype('float32'))+1e-19
    N1 = Norm(M1)
    M1 = Mult_by_const(M1, 1/N1)
    print('Normalising first input area to 1: ', Norm(M1))

    M2 = np.fft.fftshift(M2.astype('float32')) + 1e-19
    N2 = Norm(M2)
    M2 = Mult_by_const(M2, M2.shape[0]/N2)
    print('Normalising second input area to 1: ', Norm(M2))

    # Initialise phase
    if Phase is not None:
        Phase = np.fft.fftshift(Phase.astype('float32'))
    else:
        Phase = np.angle(ifft(M2*np.exp(1j*np.pi*np.random.rand(*M2.shape)))).astype('float32')

    # Initialise WF
    WF = np.ones_like(M1, dtype='complex64')
    Input = np.ones_like(M1, dtype='complex64')
    Output = np.ones_like(M1, dtype='complex64')
    Delta = np.ones_like(M1, dtype='complex64')

    Input = Build_WF(WF, M1, Phase)

    ERR = []

    for i in range(N_iter):

        # Propagation
        Real_space = fft(Input)

        # Correction in real space!
        Real_space = Update_WF(Real_space, M2)

        # Back Propagation
        Output = ifft(Real_space)
        ERR.append(Error(Output, M1))

        # Correction in Fourier space!
        Delta = Delta_WF(Delta, Input, Output, M1)
        Input = Update_Input(Input, Delta, beta)

    return Output, ERR


# ---------------------------------------------------------------------------
# Gerchberg-Saxton (error reduction)
# ---------------------------------------------------------------------------

def Gerchberg_Saxton(Module1, Module2, Phase=None, threshold=0.1, N_iter=1000):

    # Normalise and rescale the inputs
    Module1 = np.fft.ifftshift(Module1.astype('float32'))
    N1 = Norm(Module1)
    Module1 = Mult_by_const(Module1, 1/N1)
    print('Normalising first input area to 1: ', Norm(Module1))

    Module2 = np.fft.fftshift(Module2.astype('float32'))
    N2 = Norm(Module2)
    Module2 = Mult_by_const(Module2, Module2.shape[0]/N2)
    print('Normalising second input area to 1: ', Norm(Module2))

    # Initialise phase
    if Phase is not None:
        Phase = np.fft.fftshift(Phase.astype('float32'))
    else:
        Phase = np.angle(ifft(Module2*np.exp(1j*np.pi*np.random.rand(*Module1.shape))))
        Phase = Phase.astype('float32')

    # Initialise WF
    Field = np.empty_like(Module1, dtype='complex64')
    Field = Build_WF(Field, Module1, Phase)

    ERR = []

    for i in range(N_iter):

        # Propagation
        Field = fft(Field)
        ERR.append(Error(Field, Module2))

        # Correction in real space!
        Field = Update_WF(Field, Module2)

        # Back Propagation
        Field = ifft(Field)

        # Correction in Fourier space!
        Field = Update_WF(Field, Module1)

        if ERR[-1] < threshold:
            return Field, ERR

    return Field, ERR


# ---------------------------------------------------------------------------
# Gradient Pursuit (GPS), Miao group, with OSS-style smoothing
# ---------------------------------------------------------------------------

def GPS_algorithm(diffpat, supp, ntimes, isreal=False, sigma=0.01, initial=None):
    n1, n2 = diffpat.shape
    x_center = np.ceil(n1/2)
    y_center = np.ceil(n2/2)
    support = supp == 1
    index0 = support == 0  # support is an array of true and false

    # filter parameter
    filtercount = 10
    sub_iter = ntimes/filtercount
    FX = np.linspace(2*n1/filtercount, 2*n1, filtercount)
    KK, JJ = np.meshgrid(np.arange(1, n1+1), np.arange(1, n2+1))
    R2 = (KK - x_center)**2 + (JJ - y_center)**2

    # OSS
    Z_initial = np.clip(diffpat, a_min=0, a_max=diffpat.max())

    # initialization
    if initial is None:
        b = fft_m(support*np.random.randn(n1, n2))
        z = np.exp(1j*np.angle(b))*Z_initial
    else:
        z = fft_m(initial)
        z = z/(np.linalg.norm(z, 'fro')*np.linalg.norm(diffpat, 'fro'))

    print('Done with initialization, starting loop\n')

    y = np.zeros((n1, n2))
    dt = 1
    ds = 1
    errorF_best = 1
    u_best = np.zeros(z.shape)

    # Loop
    for t in range(ntimes):
        z_old = z
        Fy = fft_m(y)
        d = z - dt*Fy
        phase = np.angle(d)
        if t > 0.8*ntimes and sigma == 0.1:
            break
        z = (np.exp(1j*phase)*diffpat + sigma*d)/(1+sigma)
        if t == 0 and initial is not None:
            z = z_old

        # update y
        u = ifft_m(z)
        u_hat = ifft_m(2*z - z_old)
        y = y + ds*u_hat
        if isreal:
            y_hat = np.real(y)
            y_hat[y_hat < 0 | index0] = 0
            y = y - y_hat
        else:
            y[support] = 0

        # smooth out z  FX(t)^2)
        if t % sub_iter == 0:
            ind = int(t//sub_iter)
            kfilter = np.exp(-R2/(2*FX[ind]**2))
            kfilter = kfilter/kfilter.max()
            print(FX[ind])

        # low pass filter
        Fy = fft_m(y)*kfilter
        y = ifft_m(Fy)

        if t == 0:
            Z2D_best = z
            Y2D_best = y
            u_best = u

        if (t+1) % sub_iter == 0:
            z = Z2D_best
            y = Y2D_best

        if (t+1) % 2 == 0:
            rec = support*u
            z_temp = np.abs(fft_m(rec))
            errorF = np.sum(abs(z_temp-diffpat)/np.sum(diffpat))

            if t > 10 and errorF <= errorF_best:
                errorF_best = errorF
                Z2D_best = z
                Y2D_best = y
                u_best = u

        if (t+1) % 100 == 0:
            print('Niter = {},  ErrorF = {} \n'.format(t+1, errorF))

    print('All done!\n')
    return u, u_best
