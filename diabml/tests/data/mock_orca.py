#!/usr/bin/env python3
"""Stand-in for ORCA in the tests: writes the parts of an ORCA CASSCF/NEVPT2 output that diabml reads.

Energies come from $MOCK_ORCA_TABLE (JSON: input basename -> [4 SA-CASSCF energies] or "fail")."""
import json, os, sys
name = sys.argv[1][:-4]
table = json.load(open(os.environ['MOCK_ORCA_TABLE']))
key = name if name in table else name.split('_r')[0]
e = table.get(key)
if e is None and os.environ.get('MOCK_ORCA_GEOM'):
    # energies from the geometry: smooth in the coordinates, four roots 0.1 Eh apart
    txt = open(sys.argv[1]).read().split('* xyz 0 1')[1].split('*')[0].split()
    xyz = [float(v) for i, v in enumerate(txt) if i % 4]
    base = -100.0 + 0.01 * sum(v * v for v in xyz)
    e = [base + 0.1 * k for k in range(4)]
inp = open(sys.argv[1]).read()
if 'RI-MP2' in inp and 'NatOrbs' in inp:  # MP2 natural orbitals (uv_fc_check tests)
    open(f'{name}.mp2nat', 'w').write('mock')
    print('                             ****ORCA TERMINATED NORMALLY****')
    sys.exit(0)
if '%mrci' in inp:                         # SA-CASSCF + MRCI (uv_fc_check tests): the ORCA 6.1 summary, final
    # energies and MR-CI absorption table; the bright root 2 comes down 3 mEh relative to the CASSCF gap with +Q
    eci = [x - 0.4 for x in e]
    d1 = [-0.040, -0.040, -0.043, -0.040]
    po = [-0.045, -0.045, -0.049, -0.045]
    un = [-0.010] * 4
    print('MULTI-REFERENCE/MULTI-ROOT DAVIDSON CORRECTION')
    print('Root  W(ref)       E(MR-CI)         E(ref)       Delta-E      None  Davidson-1 Davidson-2 Siegbahn   Pople')
    for k in range(4):
        print(f' {k}    0.890   {eci[k]:.9f}   {e[k]:.9f}  0.400000000  0.000000 {d1[k]:.6f} -0.050000 -0.047000 {po[k]:.6f}')
    for k in range(4):
        print(f' Root=  {k}  E(unsel)=     {un[k]:.9f} ')
    fin = [eci[k] + d1[k] + un[k] for k in range(4)]
    print('TRANSITION ENERGIES')
    print('State Mult Irrep Root Block    mEh          eV      1/cm')
    for k in range(4):
        dm = (fin[k] - fin[0]) * 1000
        print(f'  {k}    1    A\'    {k}    0    {dm:.3f}      {dm * 0.0272114:.3f}   {dm * 219.4746:.1f}')
    print('MR-CI Non Relativistic Properties')
    print('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')
    for k, f in ((1, 0.001), (2, 0.12), (3, 0.0)):
        ev = (fin[k] - fin[0]) * 27.211386
        print(f"  0-1A' ->  {k}-1A'   {ev:.6f}   {ev * 8065.544:.1f}   {1239.84 / ev:.1f}   {f:.9f}   0.1 0.1 0.1 0.0")
    print('CD SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')
    print('                             ****ORCA TERMINATED NORMALLY****')
    sys.exit(0)
if 'EOM-CCSD' in inp:                      # EOM-CCSD (uv_fc_check tests): three roots, the second bright
    print(' Number of Electrons    NEL             ....   24')
    for k, ev in enumerate((3.40, 3.95, 5.10)):
        print(f'IROOT=  {k + 1}:  {ev / 27.211386:.6f} au     {ev:.3f} eV   {ev * 8065.544:.1f} cm**-1')
        print('  Amplitude    Excitation')
        print(f'   0.585747    {(10, 11, 11)[k]} ->  {12 + k}')
        print('Percentage singles character=     87.79')
    if os.environ.get('MOCK_ORCA_EOM_NOTABLE'):
        print('                             ****ORCA TERMINATED NORMALLY****')
        sys.exit(0)
    print('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')
    print('     Transition      Energy     Energy  Wavelength fosc(D2)      D2        DX        DY        DZ')
    for k, (ev, f) in enumerate(((3.40, 0.0), (3.95, 0.11), (5.10, 0.002))):
        print(f"  0-1A  ->  {k + 1}-1A   {ev:.6f}   {ev * 8065.544:.1f}   {1239.84 / ev:.1f}   {f:.9f}   0.1 0.1 0.1 0.0")
    print('                             ****ORCA TERMINATED NORMALLY****')
    sys.exit(0)
if e is not None and e != 'fail' and os.environ.get('MOCK_ORCA_UV'):
    # uv_fc_check tests: a larger basis / active space lowers the excited roots by a fixed amount
    d = 0.005 * ('aug-cc-pVTZ' in inp) + 0.002 * ('norb   10' in inp)
    e = [x - d * (k > 0) for k, x in enumerate(e)]
if 'CCSD(T)' in inp:                       # coupled cluster: the lines method_cut reads
    txt = inp.split('* xyz 0 1')[1].split('*')[0].split()
    xyz = [float(v) for i, v in enumerate(txt) if i % 4]
    ecc = -100.5 + 0.01 * sum(v * v for v in xyz)
    if os.environ.get('MOCK_ORCA_CC') == 'pairs':
        # a molecule-like potential (well9d tests): springs on all ten interatomic distances (reference distances
        # in $MOCK_ORCA_REF, JSON list in the order (0,1),(0,2),...,(3,4)) with a cubic term, plus out-of-plane
        # springs on z (the builder puts the molecular plane at z = 0)
        ref = json.load(open(os.environ['MOCK_ORCA_REF']))
        P = [xyz[3 * a:3 * a + 3] for a in range(5)]
        k = 0
        ecc = -100.5
        for a in range(5):
            for b in range(a + 1, 5):
                d = sum((P[a][c] - P[b][c]) ** 2 for c in range(3)) ** 0.5 - ref[k]
                ecc += 1.0 * d * d - 0.8 * d ** 3
                k += 1
        ecc += 0.2 * sum(P[a][2] ** 2 for a in range(5))
        if 'pVTZ' in inp:                  # a smooth basis-set difference: shorter C-H, softer C-O
            dist = lambda a, b: sum((P[a][c] - P[b][c]) ** 2 for c in range(3)) ** 0.5
            ecc += -0.01 + 0.004 * (dist(0, 3) - 1.08) + 0.003 * (dist(0, 4) - 1.08) - 0.05 * (dist(0, 1) - 1.27) ** 2
    if 'EField' in inp:                    # finite field (well9d_dipole tests): a molecule-like dipole, ORCA-mock
        # convention: E(F) = E0 + F.(mu - mu_nuc(input origin)) (electronic part only, opposite sign), so the stage
        # must find sign -1 plus the nuclear dipole about the input origin; the SCF dipole printed is 5% larger
        fl = [float(v) for v in inp.split('EField')[1].split('\n')[0].replace(',', ' ').split()]
        P = [xyz[3 * a:3 * a + 3] for a in range(5)]
        dist = lambda a, b: sum((P[a][c] - P[b][c]) ** 2 for c in range(3)) ** 0.5
        q = [0.2 + 0.3 * (dist(0, 1) - 1.27), 0.25 - 0.4 * (dist(1, 2) - 1.35), 0.0,
             0.05 + 0.2 * (dist(0, 3) - 1.08), 0.05 + 0.2 * (dist(0, 4) - 1.08)]
        q[2] = -(q[0] + q[1] + q[3] + q[4])
        Z = [6, 8, 8, 1, 1]
        B = 1.8897261246
        mu = [sum(q[a] * P[a][c] * B for a in range(5)) for c in range(3)]
        nuc = [sum(Z[a] * P[a][c] * B for a in range(5)) for c in range(3)]
        ecc += sum(fl[c] * (mu[c] - nuc[c]) for c in range(3))
        print('Total Dipole Moment    :  ' + '  '.join(f'{1.05 * m + 0.002:.6f}' for m in mu))
    open(f'{name}.gbw', 'w').write('mock')
    print('T1 diagnostic                              ...      0.0150')
    print(f'E(CCSD(T))                                 ...   {ecc:.10f}')
    print(f'FINAL SINGLE POINT ENERGY      {ecc:.10f}')
    print('                             ****ORCA TERMINATED NORMALLY****')
    sys.exit(0)
if e == 'fail':
    print('ORCA finished by error termination in CASSCF'); sys.exit(1)
open(f'{name}.gbw', 'w').write('mock')
print('---- THE CAS-SCF GRADIENT HAS CONVERGED ----')
print('CASSCF RESULTS')
for k, x in enumerate(e):
    print(f'ROOT   {k}:  E=    {x:.10f} Eh')
print('NEVPT2 Results')
for x in e:
    print(f'\t Total Energy (E0+dE)    : E  = {x - 0.43:.12f}')
print('QD-NEVPT2 Results')
print('QD-NEVPT2 TOTAL ENERGIES')
for k, x in enumerate(e):
    print(f"   {k}:    {k}    1   A'  {x - 0.43 - 0.0001 * (k == 0):.6f}    EDIAG[{k}] 0.0")
if os.environ.get('MOCK_ORCA_UV'):
    q = [x - 0.43 - 0.0001 * (k == 0) for k, x in enumerate(e)]
    for head, en in (('CASSCF (NEVPT2 diagonal energies)', [x - 0.43 for x in e]), ('QD-NEVPT2', q)):
        print(head + ' UV, CD spectra and dipole moments')
        print('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')
        print('     Transition      Energy     Energy  Wavelength fosc(D2)      D2        DX        DY        DZ')
        for k in range(1, len(en)):
            ev = (en[k] - en[0]) * 27.211386
            f = (0.002, 0.1, 0.001)[k - 1] if k <= 3 else 0.0      # root 2 bright: not the model's index
            print(f"  0-1A' ->  {k}-1A'   {ev:.6f}   {ev * 8065.544:.1f}   {1239.84 / ev:.1f}   {f:.9f}   0.1 0.1 0.1 0.0")
        print('CD SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')
    print('   N(occ)=  1.95000 1.90000 1.60000 0.40000 0.10000 0.05000')
print('                             ****ORCA TERMINATED NORMALLY****')
