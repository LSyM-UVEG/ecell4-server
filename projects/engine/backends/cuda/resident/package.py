"""Add the resident extension to verified engines without recompiling HTTP code.

Every existing CArchive entry and the customized .build bootloader are preserved
byte for byte. Original native modules remain independent scientific references.
"""
import argparse,hashlib,json,struct,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[4]
COOKIE=struct.Struct('!8sIIII64s');ENTRY=struct.Struct('!IIIIBc');MAGIC=b'MEI\014\013\012\013\016'
def sha(data):return hashlib.sha256(data).hexdigest()
def repack(source,destination,additions):
    data=source.read_bytes();end=data.rfind(MAGIC)
    if end<0:raise ValueError('Missing PyInstaller archive')
    magic,length,toc_offset,toc_size,version,python=COOKIE.unpack_from(data,end);start=end+COOKIE.size-length
    entries=[];cursor=start+toc_offset;old={}
    while cursor<start+toc_offset+toc_size:
        size,offset,packed,unpacked,compressed,kind=ENTRY.unpack_from(data,cursor);name=data[cursor+ENTRY.size:cursor+size].rstrip(b'\0').decode()
        raw=data[start+offset:start+offset+packed];entries.append((name,kind,compressed,unpacked,raw));old[name]=sha(raw);cursor+=size
    for name,content in additions.items():
        if name in old:raise ValueError('Extension already installed: '+name)
        entries.append((name,b'b' if name.endswith(('.dll','.so')) else b'x',1,len(content),zlib.compress(content,9)))
    archive=bytearray();toc=bytearray()
    for name,kind,compressed,unpacked,raw in entries:
        namebytes=name.encode()+b'\0';size=(ENTRY.size+len(namebytes)+15)//16*16
        toc.extend(ENTRY.pack(size,len(archive),len(raw),unpacked,compressed,kind));toc.extend(namebytes.ljust(size-ENTRY.size,b'\0'));archive.extend(raw)
    offset=len(archive);archive.extend(toc);archive.extend(COOKIE.pack(magic,len(archive)+COOKIE.size,offset,len(toc),version,python))
    output=data[:start]+archive;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(output);destination.chmod(0o755)
    # Verify the serialized result, not only the in-memory assembly.
    check=destination.read_bytes();new_end=check.rfind(MAGIC);_,nlength,ntoc,nsize,_,_=COOKIE.unpack_from(check,new_end);nstart=new_end+COOKIE.size-nlength;cursor=nstart+ntoc;seen={}
    while cursor<nstart+ntoc+nsize:
        size,pos,packed,_,_,_=ENTRY.unpack_from(check,cursor);name=check[cursor+ENTRY.size:cursor+size].rstrip(b'\0').decode();seen[name]=sha(check[nstart+pos:nstart+pos+packed]);cursor+=size
    assert all(seen[n]==value for n,value in old.items());assert check[:nstart]==data[:start]
    return dict(input_sha256=sha(data),output_sha256=sha(output),size=len(output),unchanged_archive_entries=len(old),bootloader_sha256=sha(data[:start]),additions={n:sha(v) for n,v in additions.items()})
def main():
    p=argparse.ArgumentParser();p.add_argument('--windows-library',type=Path,required=True);p.add_argument('--linux-library',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--source-dir',type=Path,default=ROOT/'Bin');a=p.parse_args()
    sources={str(path.relative_to(ROOT)):sha(path.read_bytes()) for path in HERE.iterdir() if path.suffix in ('.hpp','.cpp','.cu','.py','.json')}
    report={'version':'resident-experimental-v1','implementation':'resident-experimental-v1-opt2','ecell4_base':'2.1.2+lsym.7','sources':sources,'artifacts':{}}
    for platform,lib in [('windows',a.windows_library),('linux',a.linux_library)]:
        descriptor=json.dumps(dict(version=report['version'],implementation=report['implementation'],sources=sources,library_sha256=sha(lib.read_bytes()),server_integration='explicit Python API; existing HTTP backend unchanged',cuda_tested_platform='Windows RTX 4070; Linux CPU and driver absence checked'),indent=2).encode()
        additions={'lsym_resident.py':(HERE/'lsym_resident.py').read_bytes(),lib.name:lib.read_bytes(),'resident-build.json':descriptor}
        for variant in ('canonical','threads','cuda'):
            name=f'E-Cell4-Engine-{variant}'+('.exe' if platform=='windows' else '-linux-x86_64')
            report['artifacts'][name]=repack(a.source_dir/name,a.output/name,additions)
    (a.output/'resident-package.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
