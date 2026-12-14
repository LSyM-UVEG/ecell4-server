"""Build the isolated resident addon. Run inside a supported MSVC shell on Windows.
All intermediates and compiler temporary files stay in the project's .build/.
Linux can consume the versioned PTX without installing a CUDA toolkit.
"""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
def main():
    p=argparse.ArgumentParser();p.add_argument('--ptx',action='store_true');p.add_argument('--nvcc',default='nvcc');p.add_argument('--out',type=Path,default=ROOT/'.build/resident/bin');a=p.parse_args()
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True);tmp=ROOT/'.build/resident/tmp';tmp.mkdir(parents=True,exist_ok=True)
    os.environ.update(TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp))
    inputs=['ResidentCore.hpp','ResidentWalk.hpp','resident.cu','resident_grid.cu']
    hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in inputs}
    if a.ptx:
        text='#pragma once\n'
        # Keep the original module loadable on devices without cooperative launch.
        for stem,arch in [('resident','52'),('resident_grid','60')]:
            dst=tmp/(stem+'.ptx')
            subprocess.run([a.nvcc,'--ptx','-std=c++14','--gpu-architecture=compute_'+arch,'--fmad=false','-o',str(dst),str(HERE/(stem+'.cu'))],check=True)
            ptx=dst.read_text().replace('\r\n','\n')
            text+='static const char '+stem+'_ptx[]=\n'+'\n'.join(json.dumps(ptx[i:i+4096]) for i in range(0,len(ptx),4096))+';\n'
        (HERE/'ResidentPtx.hpp').write_text(text,encoding='utf-8',newline='\n')
        (HERE/'ptx.json').write_text(json.dumps({'sources':hashes,'ptx_sha256':hashlib.sha256(text.encode()).hexdigest(),'compiler':subprocess.check_output([a.nvcc,'--version'],text=True)},indent=2)+'\n')
    manifest=json.loads((HERE/'ptx.json').read_text())
    if manifest['sources']!=hashes or manifest['ptx_sha256']!=hashlib.sha256((HERE/'ResidentPtx.hpp').read_bytes()).hexdigest():raise RuntimeError('Stale resident PTX: regenerate before building')
    src=str(HERE/'ResidentEngine.cpp')
    if os.name=='nt':cmd=['cl','/nologo','/std:c++17','/O2','/EHsc','/fp:strict','/MD','/LD',src,'/Fo'+str(a.out/'resident.obj'),'/Fe'+str(a.out/'lsym_resident.dll')]
    elif sys.platform=='darwin':
        metal=HERE.parents[1]/'metal'
        shader=(metal/'Transactions.metal').read_text(encoding='utf-8')
        (tmp/'MetalSource.hpp').write_text('static const char metal_source[]=R"MSL('+shader+')MSL";\n')
        cmd=['clang++','-std=c++17','-O3','-dynamiclib','-fno-fast-math','-ffp-contract=off',
             '-fobjc-arc','-mmacosx-version-min=15.0','-I'+str(tmp),src,str(metal/'MetalExecutor.mm'),
             '-framework','Metal','-framework','Foundation','-o',str(a.out/'liblsym_resident.dylib')]
    else:cmd=['g++','-std=c++17','-O3','-fPIC','-shared','-fno-fast-math','-ffp-contract=off','-pthread',src,'-ldl','-o',str(a.out/'liblsym_resident.so')]
    subprocess.run(cmd,check=True,cwd=a.out)
if __name__=='__main__':main()
