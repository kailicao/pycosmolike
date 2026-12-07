"""FAST-PT's tensor-term expansion and the Wigner symbols it needs.

Translates cfastpt/utils_cfastpt.c and its header cfastpt/utils_cfastpt.h (cocoa-cosmolike-core, 3ab49b0): the
expansion of the terms {alpha, beta, l1, l2, l} into the terms {alpha, beta, J1, J2, Jk} with Wigner-symbol
coefficients (J_table), and the 3-j and 6-j symbols it uses. The C math library's functions are those of Python's
`math` module (lgamma, exp, tgamma as math.gamma).
"""

import math

import numpy as np


# The static table of factorial (C lines 8-9): 0! to 14!, as C's long.
_factorial_FACTORIAL_LIST = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880,
                                      3628800, 39916800, 479001600, 6227020800, 87178291200], dtype=np.int64)


def factorial(n: int) -> float:
    """n!, from a table up to 14 and from the gamma function above (no caller: the Wigner functions use lgamma).

    Translates: cfastpt/utils_cfastpt.c#factorial (3ab49b0)

    Parameters: n, a nonnegative integer (a negative one stops the program).
    Returns: n! as a double.
    """
    # A negative argument stops the program (C lines 10-13).
    if n < 0:
        print("factorial(n): n=%d \n" % n, end="")
        raise SystemExit(1)

    # Above the table, the gamma function (C lines 14-16); C's tgamma is math.gamma.
    if n > 14:
        return math.gamma(n + 1.0)
    return float(_factorial_FACTORIAL_LIST[n])


def wigner_3j_jjj_000(j1: int, j2: int, j3: int) -> float:
    """The Wigner 3-j symbol (j1 j2 j3; 0 0 0), in closed form, computed with logarithms of factorials.

    Translates: cfastpt/utils_cfastpt.c#wigner_3j_jjj_000 (3ab49b0)

    Parameters: j1, j2, j3, integer angular momenta (>= 0).
    Returns: the symbol, or 0.0 if a selection rule is violated.
    """
    # Selection rule 1: J = j1 + j2 + j3 must be even (C lines 48-50).
    J = j1 + j2 + j3
    if J % 2 != 0: return 0.0

    # Selection rule 2: the triangle inequality (C lines 52-57).
    ab_c = j1 + j2 - j3  # = J - 2*j3
    ac_b = j1 + j3 - j2  # = J - 2*j2
    bc_a = j2 + j3 - j1  # = J - 2*j1
    if ab_c < 0 or ac_b < 0 or bc_a < 0: return 0.0

    # The overall sign (-1)^(J/2) (C lines 59-61); J is even, so J // 2 is C's J / 2.
    halfJ = J // 2

    sign = (-1 if halfJ % 2 else 1)

    # The logarithm of Delta and of the factorial ratio, then one exponential (C lines 63-79).
    log_delta = 0.5 * (math.lgamma(ab_c + 1) +
                       math.lgamma(ac_b + 1) +
                       math.lgamma(bc_a + 1) -
                       math.lgamma(J + 2))

    log_result = (log_delta +
                  math.lgamma(halfJ + 1) -
                  math.lgamma(halfJ - j1 + 1) -
                  math.lgamma(halfJ - j2 + 1) -
                  math.lgamma(halfJ - j3 + 1))

    return sign * math.exp(log_result)


def wigner_6j(j1: int, j2: int, j3: int, j4: int, j5: int, j6: int) -> float:
    """The Wigner 6-j symbol {j1 j2 j3; j4 j5 j6}, by Racah's sum, computed with logarithms of factorials.

    Translates: cfastpt/utils_cfastpt.c#wigner_6j (3ab49b0)

    Parameters: j1 to j6, integer angular momenta (>= 0).
    Returns: the symbol, or 0.0 if a triangle condition is violated.
    """
    # Racah's variables: W(a, b, c, d; e, f) = W(j1, j2, j5, j4; j3, j6) (C lines 123-124).
    a = j1; b = j2; c = j5; d = j4; e = j3; f = j6

    # The triangle conditions of the four triads (a,b,e), (c,d,e), (a,c,f), (b,d,f) (C lines 126-130).
    if a+b-e < 0 or a+e-b < 0 or b+e-a < 0: return 0.0
    if c+d-e < 0 or c+e-d < 0 or d+e-c < 0: return 0.0
    if a+c-f < 0 or a+f-c < 0 or c+f-a < 0: return 0.0
    if b+d-f < 0 or b+f-d < 0 or d+f-b < 0: return 0.0

    # The logarithm of the product of the four triangle coefficients (C lines 132-140).
    log_pf = 0.5 * (math.lgamma(a+b-e+1) + math.lgamma(a+e-b+1) + math.lgamma(b+e-a+1) - math.lgamma(a+b+e+2)
                    + math.lgamma(c+d-e+1) + math.lgamma(c+e-d+1) + math.lgamma(d+e-c+1) - math.lgamma(c+d+e+2)
                    + math.lgamma(a+c-f+1) + math.lgamma(a+f-c+1) + math.lgamma(c+f-a+1) - math.lgamma(a+c+f+2)
                    + math.lgamma(b+d-f+1) + math.lgamma(b+f-d+1) + math.lgamma(d+f-b+1) - math.lgamma(b+d+f+2))

    # The bounds of Racah's sum (C lines 142-150).
    imin = a+b+e if (a+b+e > c+d+e) else c+d+e
    if a+c+f > imin: imin = a+c+f
    if b+d+f > imin: imin = b+d+f

    imax = a+b+c+d if (a+b+c+d < a+d+e+f) else a+d+e+f
    if b+c+e+f < imax: imax = b+c+e+f

    # Racah's sum, each term (-1)^i (i+1)! over seven factorials, times the prefactor (C lines 152-174).
    sum = 0.0
    for i in range(imin, imax + 1):
        log_term = (math.lgamma(i+2)
                    - math.lgamma(i-a-b-e+1) - math.lgamma(i-c-d-e+1)
                    - math.lgamma(i-a-c-f+1) - math.lgamma(i-b-d-f+1)
                    - math.lgamma(a+b+c+d-i+1) - math.lgamma(a+d+e+f-i+1)
                    - math.lgamma(b+c+e+f-i+1))
        sign = (-1 if i % 2 else 1)
        sum += sign * math.exp(log_pf + log_term)
    return sum


def J_table(Ncols: int, Nterms: int, terms: np.ndarray, coeff_A: np.ndarray,
            out: np.ndarray, coeff_out: np.ndarray) -> int:
    """Expand the terms {alpha, beta, l1, l2, l} into the terms {alpha, beta, J1, J2, Jk} with coefficients A*B.

    Translates: cfastpt/utils_cfastpt.c#J_table (3ab49b0)

    Parameters:
        Ncols: the number of columns per row (always 5).
        Nterms: the number of input terms.
        terms: int array [Nterms][Ncols], the input terms.
        coeff_A: double array [Nterms], their coefficients.
        out: int array [Nmax][Ncols], written: the output terms (the caller sizes it; not checked).
        coeff_out: double array [Nmax], written: their coefficients.
    Returns: the number of output rows written (the program stops if it is 0).
    """
    row = 0
    for i in range(Nterms):
        # One input term (C lines 230-235).
        alpha = terms[i, 0]  # noqa: F841
        beta = terms[i, 1]  # noqa: F841
        l1 = int(terms[i, 2])
        l2 = int(terms[i, 3])
        l = int(terms[i, 4])
        cA = coeff_A[i]

        # The J1 loop, coupling (l, l2), from |l-l2| in steps of 2 (C lines 237-242).
        for J1 in range(abs(l-l2), l+l2 + 1, 2):
            w1 = wigner_3j_jjj_000(J1, l2, l)
            if w1 == 0.0: continue

            # The J2 loop, coupling (l1, l), from |l1-l| in steps of 2 (C lines 244-250).
            for J2 in range(abs(l1-l), l1+l + 1, 2):
                w2 = wigner_3j_jjj_000(l1, J2, l)
                if w2 == 0.0: continue

                # The Jk bounds: the intersection of the two triangle ranges, with the parity fixed (C lines 252-261).
                Jk_min = abs(l1-l2)
                if abs(J1-J2) > Jk_min: Jk_min = abs(J1-J2)
                if (Jk_min + l1 + l2) % 2 != 0: Jk_min += 1
                Jk_max = l1+l2
                if J1+J2 < Jk_max: Jk_max = J1+J2

                for Jk in range(Jk_min, Jk_max + 1, 2):
                    # The remaining Wigner symbols, with an early exit on zero (C lines 264-270).
                    w3 = wigner_3j_jjj_000(l1, l2, Jk)
                    if w3 == 0.0: continue
                    w4 = wigner_3j_jjj_000(J1, J2, Jk)
                    if w4 == 0.0: continue
                    w6 = wigner_6j(J1, J2, Jk, l1, l2, l)
                    if w6 == 0.0: continue

                    # The sign (-1)^(l + (J1+J2+Jk)/2) and the prefactor (C lines 272-277); J1+J2+Jk is even.
                    sign = (-1 if (l + (J1+J2+Jk) // 2) % 2 else 1)

                    pf = sign * (2*J1+1) * (2*J2+1) * (2*Jk+1) / (math.pi * math.pi * math.pi)

                    # The output row: the input columns, then J1, J2, Jk in columns 2-4 (C lines 279-286).
                    for c in range(Ncols):
                        out[row, c] = terms[i, c]
                    out[row, 2] = J1
                    out[row, 3] = J2
                    out[row, 4] = Jk

                    # The combined coefficient coeff_A * coeff_B (C lines 288-290).
                    coeff_out[row] = cA * pf * w1 * w2 * w3 * w4 * w6
                    row += 1

    # An empty expansion stops the program (C lines 295-299).
    if row == 0:
        print("J_table empty! Check input coefficients!\n", end="")
        raise SystemExit(1)
    return row
