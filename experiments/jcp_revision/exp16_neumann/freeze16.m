function freeze16(p,key,names)
path=fullfile(p.data,key+"_sources.mat");
src=struct;
for name=names
    f=which(name);
    assert(~isempty(f),'Missing %s',name);
    src.(name)=fileread(f);
end
if isfile(path)
    assert(isequal(src,load(path)),'Changed %s source: use a new run directory.',key);
else
    save16(char(path),src);
end
end
