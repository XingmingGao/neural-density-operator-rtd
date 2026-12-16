function model=network17(job,smoke)
p=config17;
if ~ismember(string(job),p.jobs)
    model=network16(job,smoke);
    return
end
env=pyenv;
if env.Status=="NotLoaded"
    pyenv('Version',p.py,'ExecutionMode','OutOfProcess');
end
insert(py.sys.path,int32(0),p.root);
module=py.importlib.import_module('nn17');
assert(strcmpi(char(py.str(module.BASE)),p.data));
model=module.Predictor(char(job),logical(smoke));
end
