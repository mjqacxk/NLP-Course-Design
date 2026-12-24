export type PendingCourseRequest={request_id:string;question:string;conversation_id?:string;[key:string]:unknown}
type Storage=Pick<globalThis.Storage,'getItem'|'setItem'|'removeItem'>
export function saveCourseRequest(storage:Storage,request:PendingCourseRequest){
 storage.setItem('course-pending-request',JSON.stringify(request))
 storage.setItem('course-pending-run',request.request_id)
}
export function readCourseRequest(storage:Storage):PendingCourseRequest|undefined{
 try{const value=JSON.parse(storage.getItem('course-pending-request')||'null');if(value&&/^[a-f0-9]{32}$/.test(value.request_id)&&typeof value.question==='string')return value}catch{/* A legacy ID can still be recovered. */}
 const id=storage.getItem('course-pending-run');return id&&/^[a-f0-9]{32}$/.test(id)?{request_id:id,question:''}:undefined
}
export function clearCourseRequest(storage:Storage){storage.removeItem('course-pending-run');storage.removeItem('course-pending-request')}

export function createResponseGuard(){
 let revision=0
 return {next:()=>++revision,current:(value:number)=>value===revision,invalidate:()=>{revision++}}
}
