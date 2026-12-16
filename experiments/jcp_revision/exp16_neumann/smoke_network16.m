function smoke_network16
p=config16; q=load(fullfile(p.data,'dataset.mat'),'X','group','st');
ix=find(q.group==2,3);
for job=p.jobs(1:5)
    model=network16(job,true);
    [~,batch]=call16(model,q.X(ix,:,:),q.st);
    assert(isequal(size(batch),[3 136]) && all(isfinite(batch),'all'));
    for j=1:3
        [~,one]=call16(model,q.X(ix(j),:,:),q.st);
        assert(norm(one-batch(j,:))<1e-4*norm(one));
    end
    fprintf('%s: verified single and batch predictions\n',job);
end
end
