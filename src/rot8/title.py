"""ASCII-art title banner printed at rot8 startup."""

from importlib.metadata import version as _pkg_version

github: str = ""
version: str = _pkg_version("rot8")

text: str = f"""
██████╗  ██████╗ ████████╗ █████╗ 
██╔══██╗██╔═══██╗╚══██╔══╝██╔══██╗
██████╔╝██║   ██║   ██║   ╚█████╔╝
██╔══██╗██║   ██║   ██║   ██╔══██╗
██║  ██║╚██████╔╝   ██║   ╚█████╔╝
╚═╝  ╚═╝ ╚═════╝    ╚═╝    ╚════╝ 
                                   
                       

---   Andrea Pellegrini  ---


MIT license
v. {version}

GitHub: {github}

"""

title: str = "\n".join([line.center(60, " ") for line in text.splitlines()])

if __name__=='__main__':
    print(title)
