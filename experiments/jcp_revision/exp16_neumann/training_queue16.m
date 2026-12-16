function training_queue16(smoke)
p=config16;
assert(isfile(fullfile(p.data,'dataset.mat')));
if smoke
    jobs=p.jobs(1:5); opt=" --smoke";
else
    jobs=p.jobs; opt="";
end
for job=jobs
    fprintf('%s %s start\n',char(datetime('now')),job);
    cmd=sprintf('"%s" -B -u "%s" %s%s',p.py,fullfile(p.root,'nn16.py'),job,opt);
    status=system(cmd,'-echo');
    assert(status==0,'Training failure %s, status %d',job,status);
end
if smoke
    smoke_network16;
    save16(fullfile(p.data,'smoke_pass.mat'),struct('jobs',jobs));
end
end
