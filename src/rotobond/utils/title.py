"""ASCII art title screen and version string for rotobond."""

from importlib.metadata import version as _get_version

github: str = ""
version: str = _get_version("rot8")

text: str = f"""
██████╗  ██████╗ ████████╗ ██████╗ ██████╗  ██████╗ ███╗   ██╗██████╗ 
██╔══██╗██╔═══██╗╚══██╔══╝██╔═══██╗██╔══██╗██╔═══██╗████╗  ██║██╔══██╗
██████╔╝██║   ██║   ██║   ██║   ██║██████╔╝██║   ██║██╔██╗ ██║██║  ██║
██╔══██╗██║   ██║   ██║   ██║   ██║██╔══██╗██║   ██║██║╚██╗██║██║  ██║
██║  ██║╚██████╔╝   ██║   ╚██████╔╝██████╔╝╚██████╔╝██║ ╚████║██████╔╝
╚═╝  ╚═╝ ╚═════╝    ╚═╝    ╚═════╝ ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝╚═════╝ 
                                    
                       

---   Andrea Pellegrini  ---


MIT license
v. {version}

GitHub: {github}

"""

title: str = "\n".join([line.center(60, " ") for line in text.splitlines()])

if __name__ == "__main__":
    print(title)
