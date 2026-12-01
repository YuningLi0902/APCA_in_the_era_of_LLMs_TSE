import subprocess


def SubprocessRun(cmd_list, env=None):
    if env and type(env) is dict:
        stdout = subprocess.run(cmd_list, stdout=subprocess.PIPE, env=env).stdout
    else:
        stdout = subprocess.run(cmd_list, stdout=subprocess.PIPE).stdout
    try:
        output = stdout.decode('utf-8')
    except UnicodeDecodeError:
        output = stdout.decode('iso-8859-1')
    return output


def ReplaceDirName(path, source, target):
    path_part = path.split('/')
    for i in range(len(path_part)):
        if path_part[i] == source:
            path_part[i] = target
    path_result = '/'.join(path_part)
    return path_result
