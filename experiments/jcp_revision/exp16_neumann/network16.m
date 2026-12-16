function model=network16(job,smoke)
p=config16;
env=pyenv;
if env.Status=="NotLoaded"
    pyenv('Version',p.py,'ExecutionMode','OutOfProcess');
end
insert(py.sys.path,int32(0),p.root);
module=py.importlib.import_module('nn16');
assert(strcmpi(char(py.str(module.HERE)),p.root));
model=module.Predictor(char(job),logical(smoke));
end
